import os
from dotenv import load_dotenv
from roboflow import Roboflow

# Load environment variables from .env file
load_dotenv()

# Retrieve API credentials and configurations
api_key = os.getenv("ROBOFLOW_API_KEY")
workspace_id = os.getenv("ROBOFLOW_WORKSPACE_ID")
project_id = os.getenv("ROBOFLOW_PROJECT_ID")

rf = Roboflow(api_key=api_key)
workspace = rf.workspace(workspace_id)

# Upload dataset in parallel using workspace.upload_dataset
# This correctly associates the images in images/ with their YOLO annotations in labels/
workspace.upload_dataset(
    dataset_path="./testdata/cookie-train-6",
    project_name=project_id,
    num_workers=20,          # Concurrent uploads (max 25 recommended)
    batch_name="batch_001",   # Groups these images together for tracking
    is_prediction=True
)

# workspace.upload_dataset("./testdata/cookie-train-6.zip", project_name=project_id)
