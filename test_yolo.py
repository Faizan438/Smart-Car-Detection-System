import cv2
from ultralytics import YOLO
from db import supabase
from datetime import datetime
import os
import time

# -----------------------------
# MODEL
# -----------------------------
model = YOLO("yolov8n.pt")
model.fuse()

cap = cv2.VideoCapture("test.mp4")

if not cap.isOpened():
    print("Video not found")
    exit()

cv2.namedWindow("Car Counter", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Car Counter", 900, 600)

# -----------------------------
# SYSTEM STATE
# -----------------------------
count = 0
tracking_history = {} # track_id -> {"frames_seen": int, "counted": bool}

# -----------------------------
# COLOR DETECTION
# -----------------------------
def get_color(img):
    if img is None or img.size == 0:
        return "Unknown"
    avg = img.mean(axis=0).mean(axis=0)
    b, g, r = avg
    if r > g and r > b:
        return "Red"
    elif g > r and g > b:
        return "Green"
    elif b > r and b > g:
        return "Blue"
    return "Gray"

# -----------------------------
# MAIN LOOP
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (900, 600))
    now = time.time()

    # 🔥 YOLO tracking (ByteTrack)
    results = model.track(frame, persist=True, conf=0.25, classes=[2], verbose=False, tracker="bytetrack.yaml")
    
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        
        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = box
            
            if track_id not in tracking_history:
                tracking_history[track_id] = {
                    "frames_seen": 0, 
                    "counted": False
                }
            
            hist = tracking_history[track_id]
            hist["frames_seen"] += 1

            # Visual Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # --- COUNT ONCE LOGIC ---
            if not hist["counted"] and hist["frames_seen"] >= 6:
                hist["counted"] = True
                count += 1
                color = get_color(frame[y1:y2, x1:x2])
                print(f"COUNT: New car detected! Total: {count} (ID: {track_id})")

                car_img = frame[y1:y2, x1:x2]
                if car_img.size == 0:
                    continue

                # Direct Memory Upload
                img_name = f"car_{count}.jpg"
                _, buffer = cv2.imencode(".jpg", car_img)
                img_bytes = buffer.tobytes()

                try:
                    supabase.storage.from_("cars").upload(
                        img_name,
                        img_bytes,
                        {"upsert": "true", "content-type": "image/jpeg"}
                    )

                    public_url = supabase.storage.from_("cars").get_public_url(img_name)
                    if isinstance(public_url, dict):
                         public_url = public_url.get("publicUrl") or public_url.get("publicURL")
                    
                    supabase.table("cars").insert({
                        "image_url": public_url,
                        "color": color,
                        "entry_time": datetime.utcnow().isoformat(),
                        "slot_number": count,
                        "status": "parked"
                    }).execute()
                    print(f"SUCCESS: Car {count} uploaded to Supabase")

                except Exception as e:
                    print("Upload/DB error:", e)

    # UI
    cv2.putText(frame, f"Total Unique Cars: {count}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Car Counter", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()