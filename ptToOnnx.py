from ultralytics import YOLO

model = YOLO("best.pt")
# Exporting with format="onnx" creates a 'best.onnx' file optimized for C++
model.export(format="onnx", imgsz=640, dynamic=False)