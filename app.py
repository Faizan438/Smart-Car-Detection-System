import os
import cv2
import time
import queue
import threading
from datetime import datetime
from flask import Flask, render_template, request, Response, jsonify
from werkzeug.utils import secure_filename
from ultralytics import YOLO
from db import supabase

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# 🔥 Load model once (speed mode ON)
model = YOLO("yolov8n.pt")
model.fuse()  # faster inference

current_video_path = None
car_count = 0
is_streaming = False

# 🔥 Tracking state (track_id -> {frames_seen, counted})
tracking_history = {}

upload_queue = queue.Queue()

# -------------------------
# BACKGROUND UPLOADER (1 worker only)
# -------------------------
def uploader_worker():
    while True:
        try:
            img_bytes, img_name, color, slot = upload_queue.get()

            # Upload directly from memory
            supabase.storage.from_("cars").upload(
                img_name,
                img_bytes,
                {"upsert": "true", "content-type": "image/jpeg"}
            )

            url = supabase.storage.from_("cars").get_public_url(img_name)

            supabase.table("cars").insert({
                "image_url": url,
                "color": color,
                "entry_time": datetime.utcnow().isoformat(),
                "slot_number": slot,
                "status": "parked"
            }).execute()

        except Exception as e:
            print("Upload error:", e)

        upload_queue.task_done()


threading.Thread(target=uploader_worker, daemon=True).start()

# -------------------------
# COLOR (lightweight tweak)
# -------------------------
def get_color(img):
    if img is None or img.size == 0:
        return "Unknown"
    b, g, r = img.mean(axis=(0, 1))
    if r > g and r > b:
        return "Red"
    if g > r and g > b:
        return "Green"
    if b > r and b > g:
        return "Blue"
    return "Gray"

# -------------------------
# STREAM GENERATOR (OPTIMIZED)
# -------------------------
def generate_frames():
    global car_count, is_streaming, current_video_path

    if not current_video_path:
        return

    is_streaming = True
    cap = cv2.VideoCapture(current_video_path)
    if not cap.isOpened():
        print(f"ERROR: Could not open video file {current_video_path}")
        is_streaming = False
        return

    print(f"SUCCESS: Started processing {current_video_path}")
    car_count = 0
    frame_id = 0
    
    # Reset tracking history for new video
    tracking_history.clear()

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame_id += 1

        # Processing every frame for maximum accuracy
        # if frame_id % frame_skip != 0:
        #     continue

        frame = cv2.resize(frame, (640, 360))

        height, width, _ = frame.shape

        try:
            # 🔥 YOLO tracking (ByteTrack)
            results = model.track(frame, persist=True, conf=0.25, classes=[2], verbose=False, tracker="bytetrack.yaml")
            
            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                ids = results[0].boxes.id.cpu().numpy().astype(int)
                
                for box, track_id in zip(boxes, ids):
                    x1, y1, x2, y2 = box
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2

                    # Final Clean ID Tracking
                    if track_id not in tracking_history:
                        tracking_history[track_id] = {
                            "frames_seen": 0, 
                            "counted": False
                        }
                    
                    hist = tracking_history[track_id]
                    hist["frames_seen"] += 1
                    
                    # Visual feedback: Draw box around every tracked car
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"TRACKING: {track_id}", (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

                    # --- PERFECT COUNTING LOGIC ---
                    # Only count when the car is stable (seen for 6 frames)
                    if not hist["counted"] and hist["frames_seen"] >= 6:
                        hist["counted"] = True
                        car_count += 1
                        print(f"COUNT: New car detected! Total: {car_count} (ID: {track_id})")
                        
                        # Trigger memory-only upload
                        car_img = frame[y1:y2, x1:x2]
                        if car_img.size > 0:
                            _, buffer = cv2.imencode(".jpg", car_img)
                            upload_queue.put((buffer.tobytes(), f"car_{car_count}.jpg", get_color(car_img), car_count))
        except Exception as e:
            print(f"YOLO/Processing Error: {e}")
            continue

        ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        frame_bytes = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")

    cap.release()
    is_streaming = False

# -------------------------
# ROUTES
# -------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    global current_video_path, car_count

    file = request.files.get("video")
    if not file:
        return jsonify({"error": "no file"}), 400

    filename = secure_filename(file.filename)
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    current_video_path = path
    car_count = 0

    return jsonify({"status": "success", "filename": filename})

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/count")
def count():
    return jsonify({
        "count": car_count,
        "status": "LIVE" if is_streaming else "STOPPED"
    })

if __name__ == "__main__":
    app.run(threaded=True, debug=False)