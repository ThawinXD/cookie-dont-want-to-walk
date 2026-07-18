import os
import cv2
from ultralytics import YOLO

# 1. Load your local custom-trained model weights
model = YOLO("./runs/detect/train-8/weights/best.pt")

# 2. Paths for new images and where to save predictions
folder_name = "cookie-train-6"
IMAGE_DIR = f"./testdata/{folder_name}/images"
OUTPUT_LABELS_DIR = f"./testdata/{folder_name}/labels" # Keep images & labels in same folder

# Get class mapping names from your model
class_names = model.names

# Ensure the output directory for labels exists
os.makedirs(OUTPUT_LABELS_DIR, exist_ok=True)

for filename in os.listdir(IMAGE_DIR):
    if filename.endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(IMAGE_DIR, filename)
        
        # Read image to extract precise dimensions
        img = cv2.imread(img_path)
        h, w, _ = img.shape
        
        # Run inference using your custom weights
        results = model(img, conf=0.5) 
        
        # Generate the corresponding YOLO format .txt annotation file name
        label_file = os.path.splitext(filename)[0] + ".txt"
        label_path = os.path.join(OUTPUT_LABELS_DIR, label_file)
        
        with open(label_path, "w") as f:
            for r in results:
                for box in r.boxes:
                    # Get normalized xywh coordinates required by YOLO format
                    x_center, y_center, width, height = box.xywhn[0].tolist()
                    class_id = int(box.cls[0])
                    class_name = class_names[class_id]
                    
                    # Write in standard formatting: class x y w h
                    f.write(f"{class_name} {x_center} {y_center} {width} {height}\n")

print("Finished! All new images have been auto-labeled locally.")