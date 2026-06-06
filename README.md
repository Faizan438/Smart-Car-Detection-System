# 🚗 Smart Car Detection System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/Flask-2.0+-green.svg)](https://flask.palletsprojects.com/)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8-orange.svg)](https://github.com/ultralytics/ultralytics)

A real-time AI-powered traffic surveillance and car detection system. This project utilizes **YOLOv8** for high-accuracy vehicle detection and **Flask** to provide a dynamic, modern dashboard for monitoring traffic data.

## 🌟 Key Features

- **Real-time Detection:** High-speed vehicle detection using the Ultralytics YOLOv8 model.
- **Dynamic Dashboard:** A sleek, dark-themed UI for monitoring live feeds and statistics.
- **Tracking & Counting:** Automated car counting and tracking across video frames.
- **Database Integration:** Seamlessly records detection data to Supabase for long-term analysis.
- **Responsive Design:** Modern industrial aesthetic that works across different screen sizes.

## 📸 Demo

![Project Working](project%20working.PNG)

## 🛠️ Technology Stack

- **Backend:** Python, Flask
- **Computer Vision:** YOLOv8 (Ultralytics), OpenCV
- **Frontend:** HTML5, CSS3 (Modern Industrial UI), JavaScript (Polling/Updates)
- **Database:** Supabase (PostgreSQL)

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Git

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sarukhmazari/Smart_Car_Detection.git
   cd Smart_Car_Detection
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows
   .\venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install flask opencv-python ultralytics supabase python-dotenv
   ```

4. **Environment Setup:**
   Create a `.env` file in the root directory and add your Supabase credentials:
   ```env
   SUPABASE_URL=your_supabase_url
   SUPABASE_KEY=your_supabase_key
   ```

5. **Run the application:**
   ```bash
   python app.py
   ```

## 📂 Project Structure

```text
Smart_Car_Detection/
├── app.py              # Main Flask Application
├── db.py               # Supabase Database Operations
├── static/             # Assets (CSS, JS, Images)
├── templates/          # HTML Templates
├── uploads/            # Temporary storage for uploaded videos
├── yolov8n.pt          # YOLO Model (Download separately)
└── README.md           # Project Documentation
```



