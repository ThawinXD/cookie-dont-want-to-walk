import cv2
import os

video_name = "cookie-state-1-train-3"
video_path = f"./video/{video_name}.mp4"
output_dir = f"./testdata/{video_name}-raw"
os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)

# Set the interval: how many frames to skip before saving another
# If video is 60 FPS, setting skip_interval = 30 extracts exactly 1 frame per 0.5 second
skip_interval = int(fps / 2)  
# skip_interval = int(fps)  

frame_count = 0
saved_count = 0

print("Extracting frames...")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break  # End of video
        
    # Only save the frame if it lands on our interval target
    if frame_count % skip_interval == 0:
        filename = os.path.join(output_dir, f"{video_name}_frame_{saved_count:04d}.png")
        # Save as PNG to maintain high fidelity for model training
        cv2.imwrite(filename, frame)
        saved_count += 1
        
    frame_count += 1

cap.release()
print(f"Done! Saved {saved_count} high-quality frames to '{output_dir}'.")