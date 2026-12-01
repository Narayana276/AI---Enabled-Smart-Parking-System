# 🅿️ AI-Enabled Smart Parking System (ParkEase)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-00FFFF?style=flat&logoColor=black)

An AI-powered smart parking system that uses **YOLOv8** for real-time vehicle detection and **OpenCV** for parking slot occupancy detection. It reduces vehicle search time and traffic congestion by showing which parking spaces are free, live.

---

## 🎯 Problem Statement

Finding a free parking space wastes time, increases fuel use, and adds to traffic congestion. Installing a sensor for every parking slot is expensive. This project solves it with **a single camera** that can monitor many slots at once, which makes it a more cost-effective solution.

---

## ✨ Features

- 🎥 Live video monitoring of the parking area using a camera feed
- 🚗 Real-time vehicle detection with YOLOv8 (bounding boxes and confidence scores)
- 🅿️ Slot-level occupancy detection (occupied or available)
- 📊 Live dashboard showing:
  - Total parking spaces
  - Occupied spaces
  - Available spaces
  - Occupancy percentage
  - Status of each individual slot

---

## 🏗️ System Architecture

![System Architecture](Architecture.jpeg)

---

## ⚙️ How It Works

1. **Camera:** provides a continuous live video stream of the parking area. One camera can cover multiple slots.
2. **Capture Video Feed (OpenCV):** reads the stream and extracts it frame by frame.
3. **Object Detection (YOLOv8):** each frame is analyzed in a single pass. The model draws bounding boxes around vehicles and gives their location and confidence score.
4. **Vehicle Detection:** vehicles such as cars are identified, and their bounding box coordinates are obtained.
5. **Parking Space Tracking:** every parking slot is defined manually once and stored in `polygons.json`. At runtime, the detected vehicle positions are compared with these slot coordinates. If a vehicle overlaps a slot, it is marked **occupied**; otherwise it is marked **available**.
6. **Dashboard:** the system updates the display in real time with total, occupied, and available spaces, occupancy percentage, and per-slot status.

---

## 🖥️ Dashboard

![Dashboard](Dashboard.jpeg)

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Computer Vision | OpenCV |
| Object Detection | YOLOv8 |
| Data Storage | JSON (parking slot coordinates) |

---

## 📁 Project Structure

```
AI---Enabled-Smart-Parking-System/
├── app.py              # Application script
├── main.py             # Main script
├── polygons.json       # Parking slot coordinates
├── best (1).pt         # YOLOv8 model weights
├── vid1.mp4            # Sample parking video
├── requirements.txt    # Python dependencies
├── Architecture.jpeg   # System architecture diagram
├── Dashboard.jpeg      # Dashboard screenshot
└── README.md
```

---

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Narayana276/AI---Enabled-Smart-Parking-System.git
   cd AI---Enabled-Smart-Parking-System
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   venv\Scripts\activate         # On Mac/Linux: source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ Usage

```bash
python main.py
```

The system opens the video (`vid1.mp4`), detects vehicles, and shows the live occupancy of each parking slot.

---

## 🗺️ Defining Parking Slots

Parking slots are defined once and saved in `polygons.json`. During execution, each detected vehicle's position is compared with these slot areas to decide whether a slot is occupied or available.

---

## 👤 Author

**Yanamala Narayana Reddy**
Final-year B.Tech CSE (AIML), Alliance University, Bengaluru

- GitHub:https://github.com/Narayana276/AI---Enabled-Smart-Parking-System
- Email: narayanareddy701390@gmail.com

---

⭐ If you found this project useful, consider giving it a star!
