from ultralytics import YOLO

model = YOLO("./runs/detect/train-8/weights/best.pt")
# Exporting with format="onnx" creates a 'best.onnx' file optimized for C++
model.export(format="onnx", imgsz=640, dynamic=False)