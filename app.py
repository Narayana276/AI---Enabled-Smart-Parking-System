import os
import json
import time
import threading
import numpy as np
import cv2
from flask import Flask, render_template, Response, jsonify, request
from ultralytics import YOLO

app = Flask(__name__)

# File paths
MODEL_PATH = 'best.pt' if os.path.exists('best.pt') else 'best (1).pt' if os.path.exists('best (1).pt') else 'best.pt'
VIDEO_PATH = 'vid1.mp4'
POLYGONS_FILE = 'polygons.json'

# Global State & Thread Locks
data_lock = threading.Lock()

# Load YOLO model
print(f"Loading YOLO model from {MODEL_PATH}...")
model = YOLO(MODEL_PATH)
names = model.names

# Dynamic Parking Polygons
polygons = []

def load_polygons():
    global polygons
    if os.path.exists(POLYGONS_FILE):
        try:
            with open(POLYGONS_FILE, 'r') as f:
                polygons = json.load(f)
        except Exception as e:
            print(f"Error loading polygons: {e}")
            polygons = []
    else:
        # Default sample polygons if empty
        polygons = [
            [[50, 320], [140, 320], [140, 460], [50, 460]],
            [[160, 320], [250, 320], [250, 460], [160, 460]],
            [[270, 320], [360, 320], [360, 460], [270, 460]],
            [[380, 320], [470, 320], [470, 460], [380, 460]],
            [[490, 320], [580, 320], [580, 460], [490, 460]],
            [[600, 320], [690, 320], [690, 460], [600, 460]],
            [[710, 320], [800, 320], [800, 460], [710, 460]],
            [[820, 320], [910, 320], [910, 460], [820, 460]]
        ]
        save_polygons()

def save_polygons():
    global polygons
    with open(POLYGONS_FILE, 'w') as f:
        json.dump(polygons, f)

load_polygons()

# Shared live statistics
live_stats = {
    "total_slots": len(polygons),
    "occupied_slots": 0,
    "free_slots": len(polygons),
    "occupancy_rate": 0.0,
    "slot_details": [],
    "fps": 0,
    "last_updated": time.time()
}

# Video generation function
def generate_frames():
    global polygons, live_stats
    
    cap = cv2.VideoCapture(VIDEO_PATH)
    frame_count = 0
    fps_start_time = time.time()
    processed_frames = 0
    fps = 24.0

    while True:
        ret, frame = cap.read()
        if not ret:
            # Loop video continuously, reset counter so % 3 works after restart
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_count = 0
            continue

        frame_count += 1
        # Process every 3rd frame for optimal streaming performance
        if frame_count % 3 != 0:
            continue

        frame = cv2.resize(frame, (1020, 500))
        # Use standard inference (not .track) so detections are ALWAYS returned
        # regardless of whether tracking IDs are assigned. This fixes the bug
        # where slots showed green even with a car present.
        results = model(frame, verbose=False)

        current_polygons = list(polygons)
        occupied_indices = set()
        occupied_zones_count = 0

        # Check vehicle bounding boxes against polygons using multi-point sampling
        if len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)

            for box in boxes:
                x1, y1, x2, y2 = box
                w, h = x2 - x1, y2 - y1
                
                # Multi-point sampling across the vehicle bounding box
                sample_pts = [
                    ((x1 + x2) // 2, (y1 + y2) // 2),              # Center
                    ((x1 + x2) // 2, int(y1 + h * 0.25)),           # Top-Center
                    ((x1 + x2) // 2, int(y2 - h * 0.25)),           # Bottom-Center
                    (int(x1 + w * 0.25), (y1 + y2) // 2),           # Left-Center
                    (int(x2 - w * 0.25), (y1 + y2) // 2),           # Right-Center
                ]

                for idx, poly in enumerate(current_polygons):
                    pts = np.array(poly, np.int32).reshape((-1, 1, 2))
                    is_inside = False
                    for pt in sample_pts:
                        if cv2.pointPolygonTest(pts, (float(pt[0]), float(pt[1])), False) >= 0:
                            is_inside = True
                            cv2.circle(frame, (pt[0], pt[1]), 4, (255, 0, 255), -1)
                            break
                    
                    if is_inside:
                        occupied_indices.add(idx)

        total_zones = len(current_polygons)
        occupied_zones_count = len(occupied_indices)
        free_zones_count = total_zones - occupied_zones_count
        occ_rate = round((occupied_zones_count / total_zones * 100), 1) if total_zones > 0 else 0.0

        # Draw polygon slots matching exact flow: Red = Occupied, Green = Free
        slot_status_list = []
        for idx, poly in enumerate(current_polygons):
            pts = np.array(poly, np.int32).reshape((-1, 1, 2))
            is_occ = idx in occupied_indices
            
            # Color palette in BGR: Red (0,0,255) for Occupied, Green (0,255,0) for Free
            color = (0, 0, 255) if is_occ else (0, 255, 0)
            fill_color = (40, 40, 220) if is_occ else (40, 200, 40)

            # Draw semi-transparent fill polygon overlay (40% opacity fill)
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], fill_color)
            cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
            
            # Draw boundary polygon outline
            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
            
            # Draw slot number centered inside polygon
            centroid = np.mean(pts, axis=0)[0].astype(int)
            slot_num_str = str(idx + 1)
            # Outline shadow for text readability
            cv2.putText(frame, slot_num_str, (centroid[0]-7, centroid[1]+4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(frame, slot_num_str, (centroid[0]-7, centroid[1]+4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            
            slot_status_list.append({
                "slot_id": idx + 1,
                "is_occupied": is_occ,
                "label": f"Slot {idx+1}",
                "polygon": poly
            })

        # Calculate FPS
        processed_frames += 1
        elapsed = time.time() - fps_start_time
        if elapsed >= 1.0:
            fps = round(processed_frames / elapsed, 1)
            processed_frames = 0
            fps_start_time = time.time()

        # Update thread-safe global statistics
        with data_lock:
            live_stats = {
                "total_slots": total_zones,
                "occupied_slots": occupied_zones_count,
                "free_slots": free_zones_count,
                "occupancy_rate": occ_rate,
                "slot_details": slot_status_list,
                "fps": fps,
                "last_updated": time.time()
            }

        # Draw HUD summary overlay on frame
        cv2.rectangle(frame, (10, 10), (320, 80), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (320, 80), (0, 255, 200), 1)
        cv2.putText(frame, f"PARKING AVAILABILITY HUD", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 2)
        cv2.putText(frame, f"FREE SPOTS: {free_zones_count} / {total_zones}", (20, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"OCCUPIED: {occupied_zones_count}", (20, 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        # Encode frame to JPEG
        ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ret:
            continue

        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        # Slight pause to regulate streaming frame rate (~30fps output max)
        time.sleep(0.03)

    cap.release()

# Flask Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/stats')
def get_stats():
    with data_lock:
        return jsonify(live_stats)

@app.route('/api/polygons', methods=['GET', 'POST', 'DELETE'])
def manage_polygons():
    global polygons
    if request.method == 'GET':
        return jsonify({"polygons": polygons})
    
    elif request.method == 'POST':
        data = request.json
        if 'polygon' in data and len(data['polygon']) == 4:
            polygons.append(data['polygon'])
            save_polygons()
            return jsonify({"status": "success", "polygons": polygons})
        elif 'polygons' in data:
            polygons = data['polygons']
            save_polygons()
            return jsonify({"status": "success", "polygons": polygons})
        return jsonify({"status": "error", "message": "Invalid polygon format"}), 400

    elif request.method == 'DELETE':
        action = request.args.get('action', 'pop')
        if action == 'clear':
            polygons = []
        elif action == 'pop' and len(polygons) > 0:
            polygons.pop()
        save_polygons()
        return jsonify({"status": "success", "polygons": polygons})

@app.route('/api/reset_default_polygons', methods=['POST'])
def reset_default_polygons():
    global polygons
    new_polys = []
    # Bottom row: slots 1 to 18
    b_xs = [158 + i * ((842 - 158) / 18) for i in range(19)]
    for i in range(18):
        x1, x2 = int(b_xs[i]), int(b_xs[i+1])
        new_polys.append([[x1, 195], [x2, 195], [x2, 270], [x1, 270]])
    # Top row: slots 19 to 37
    t_xs = [158 + i * ((842 - 158) / 19) for i in range(20)]
    for i in range(19):
        x1, x2 = int(t_xs[i]), int(t_xs[i+1])
        new_polys.append([[x1, 120], [x2, 120], [x2, 195], [x1, 195]])

    polygons = new_polys
    save_polygons()
    return jsonify({"status": "success", "polygons": polygons})

if __name__ == '__main__':
    print("\n========================================================")
    print(" Smart Parking System Web Application Active!")
    print(" Access Web Interface at: http://localhost:5000")
    print("========================================================\n")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
