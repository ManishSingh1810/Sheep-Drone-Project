from roboflow import Roboflow
import os
import glob
from dotenv import load_dotenv

def upload_dataset(
    dataset_dir="dataset",
    project_name="sheep-drone-detection",
    workspace_name=None,
    api_key=None,
    batch_name="auto_label_batch_1"
):
    """
    Upload the auto-labeled dataset to Roboflow.
    """
    load_dotenv()
    
    # Get API key
    if not api_key:
        api_key = os.getenv("ROBOFLOW_API_KEY")
        
    if not api_key:
        print("❌ Error: ROBOFLOW_API_KEY not found. Please set it in .env or pass as argument.")
        print("You can get your key from: https://app.roboflow.com/settings/api")
        return

    # Initialize Roboflow
    rf = Roboflow(api_key=api_key)
    
    # Get workspace (if not specified, uses default)
    if not workspace_name:
        # Try to infer workspace or use the first one
        print("Connecting to Roboflow...")
        # Note: rf.workspace() without args uses the default workspace URL from the key
        workspace = rf.workspace()
    else:
        workspace = rf.workspace(workspace_name)
        
    print(f"✅ Connected to workspace: {workspace.url}")
    
    # Create or get project
    try:
        project = workspace.project(project_name)
        print(f"✅ Found existing project: {project_name}")
    except Exception:
        print(f"Creating new project: {project_name}...")
        project = workspace.create_project(
            project_name=project_name,
            project_type="object-detection",
            project_license="MIT",
            annotation="sheep-drone-annotations"
        )
        
    print(f"Using project: {project.id}")
    
    # Upload images
    image_paths = glob.glob(os.path.join(dataset_dir, "images", "*.jpg"))
    label_dir = os.path.join(dataset_dir, "labels")
    
    print(f"Found {len(image_paths)} images to upload...")
    
    for i, img_path in enumerate(image_paths):
        # Find corresponding label
        basename = os.path.basename(img_path)
        name_no_ext = os.path.splitext(basename)[0]
        label_path = os.path.join(label_dir, f"{name_no_ext}.txt")
        
        if os.path.exists(label_path):
            print(f"[{i+1}/{len(image_paths)}] Uploading {basename}...")
            # Upload with annotation
            project.upload(
                image_path=img_path,
                annotation_path=label_path,
                batch_name=batch_name,
                split="train", # Default to training set
                num_retry_uploads=3
            )
        else:
            print(f"⚠️ Warning: No label for {basename}, uploading as null annotation...")
            project.upload(
                image_path=img_path,
                batch_name=batch_name
            )

    print("\n✅ Upload complete!")
    print(f"View your dataset at: https://app.roboflow.com/{workspace.url}/{project.id}")

if __name__ == "__main__":
    # Create a dummy .env if it doesn't exist
    if not os.path.exists(".env"):
        print("Creating template .env file...")
        with open(".env", "w") as f:
            f.write("ROBOFLOW_API_KEY=your_key_here\n")
            
    upload_dataset()
