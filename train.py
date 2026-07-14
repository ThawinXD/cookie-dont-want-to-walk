from ultralytics import YOLO

def train_game_model():
    # Load a tiny pre-trained YOLO model foundation
    model = YOLO("yolov8n.pt") 
    
    # Train the model on your custom Cookie Run dataset
    # Point 'data' directly to the absolute path of your exported data.yaml file
    model.train(
        data="./data/data.yaml", 
        epochs=50,          # Adjust based on how complex your classes are
        imgsz=640,          # Standard input image scale size
        device=0            # Use device="cpu" if you don't have a dedicated Nvidia GPU
    )

if __name__ == "__main__":
    train_game_model()