import cv2
import numpy as np
import mss
from ultralytics import YOLO
import json
import os
import sys
import time
import warnings
import logging

# Suppress YOLO deprecation warnings and logs
warnings.filterwarnings("ignore")
logging.getLogger("ultralytics").setLevel(logging.ERROR)

# Ensure UTF-8 output encoding for emojis in Windows terminals
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')


# Load your newly trained custom game weights
model = YOLO("./runs/detect/train-7/weights/best.pt")

# Create a dictionary to cache unique, vibrant colors for each class
class_colors = {}

def get_color(cls_id, num_classes):
    if num_classes <= 0:
        num_classes = 1
    if cls_id not in class_colors:
        # Generate a distinct color in HSV space and convert to BGR
        # Spreading hues evenly across 180 degrees (OpenCV Hue range is 0-179)
        hue = int((cls_id * 180 / num_classes) % 180)
        hsv = np.uint8([[[hue, 200, 255]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
        class_colors[cls_id] = tuple(int(x) for x in bgr)
    return class_colors[cls_id]


# Configure screen capture coordinates matching your emulator layout
# Default coordinates in case monitor.json is not found
DEFAULT_MONITOR = {
    "left": 506,
    "top": 228,
    "width": 1155,
    "height": 654
}

MONITOR_FILE = "monitor.json"

if os.path.exists(MONITOR_FILE):
    try:
        with open(MONITOR_FILE, "r") as f:
            monitor = json.load(f)
        print(f"📂 Loaded monitor coordinates from {MONITOR_FILE}: {monitor}")
    except Exception as e:
        print(f"⚠️ Error reading {MONITOR_FILE}, using default coordinates. Error: {e}")
        monitor = DEFAULT_MONITOR
else:
    print(f"ℹ️ {MONITOR_FILE} not found. Using default coordinates: {DEFAULT_MONITOR}")
    monitor = DEFAULT_MONITOR

print("AI Real-time Vision System Active. Press 'q' to stop.")

prev_time = time.time()
fps = 0.0

with mss.MSS() as sct:
    while True:
        # 1. Capture live screen pixels
        img = np.array(sct.grab(monitor))
        frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        
        # Calculate capture and visual processing FPS
        curr_time = time.time()
        elapsed = curr_time - prev_time
        prev_time = curr_time
        if elapsed > 0:
            current_fps = 1.0 / elapsed
            fps = 0.9 * fps + 0.1 * current_fps if fps > 0.0 else current_fps
            
        # 2. Run inference via YOLO (stream=True optimizes memory for live feeds)
        results = model(frame, stream=True, conf=0.5, device=0, half=True)
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Bounding box coordinates: [x_min, y_min, x_max, y_max]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Calculate the exact center position of the object
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                
                # Fetch class details
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                confidence = float(box.conf[0])
                
                # Retrieve unique class color
                color = get_color(cls_id, len(model.names))
                
                # Output positions directly to the terminal
                print(f"Detected [{label}] at Center X: {center_x}, Y: {center_y} (Conf: {confidence:.2f})")
                
                # Visual elements overlay
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
                cv2.putText(frame, f"{label} {confidence:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw transparent background for FPS overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (180, 50), (50, 50, 50), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

        # Display the live AI feed
        cv2.imshow("YOLO Game Vision Engine", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cv2.destroyAllWindows()