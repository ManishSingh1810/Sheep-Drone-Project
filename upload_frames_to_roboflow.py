"""
Upload Frames to Roboflow
=========================
Uploads extracted frames from data/frames_raw/ to Roboflow for labeling.
"""

from roboflow import Roboflow
import os
import glob
from src.config import get_roboflow_api_key, ROBOFLOW_WORKSPACE

# Roboflow credentials
API_KEY = get_roboflow_api_key()
WORKSPACE_NAME = ROBOFLOW_WORKSPACE
PROJECT_NAME = "sheep-drone-detection"  # Change if needed


def upload_frames(frames_dir="data/frames_raw", batch_name="extracted_frames"):
    """
    Upload frames to Roboflow.
    
    Args:
        frames_dir: Directory containing frame images
        batch_name: Name for this batch in Roboflow
    """
    print("📤 Uploading Frames to Roboflow")
    print("=" * 60)
    
    # Check if frames directory exists
    if not os.path.exists(frames_dir):
        print(f"❌ Error: Directory not found: {frames_dir}")
        return
    
    # Find all image files
    image_paths = sorted(glob.glob(os.path.join(frames_dir, "*.jpg"))) + \
                  sorted(glob.glob(os.path.join(frames_dir, "*.png")))
    
    if not image_paths:
        print(f"❌ No images found in {frames_dir}")
        return
    
    print(f"📸 Found {len(image_paths)} images to upload")
    print(f"🔗 Connecting to Roboflow...")
    
    # Initialize Roboflow
    try:
        rf = Roboflow(api_key=API_KEY)
        workspace = rf.workspace(WORKSPACE_NAME)
        print(f"✅ Connected to workspace: {WORKSPACE_NAME}")
    except Exception as e:
        print(f"❌ Error connecting to Roboflow: {e}")
        return
    
    # Get or create project
    try:
        project = workspace.project(PROJECT_NAME)
        print(f"✅ Found project: {PROJECT_NAME}")
    except Exception:
        print(f"📝 Creating new project: {PROJECT_NAME}...")
        try:
            project = workspace.create_project(
                project_name=PROJECT_NAME,
                project_type="object-detection",
                project_license="MIT",
                annotation="sheep-drone-annotations"
            )
            print(f"✅ Created project: {PROJECT_NAME}")
        except Exception as e:
            print(f"❌ Error creating project: {e}")
            return
    
    print(f"📊 Project ID: {project.id}")
    print(f"📦 Batch name: {batch_name}")
    print(f"\n🚀 Starting upload...\n")
    
    # Upload images
    uploaded = 0
    failed = 0
    
    for i, img_path in enumerate(image_paths, 1):
        basename = os.path.basename(img_path)
        print(f"[{i}/{len(image_paths)}] Uploading {basename}...", end=' ', flush=True)
        
        try:
            # Upload without annotations (raw frames for labeling)
            project.upload(
                image_path=img_path,
                batch_name=batch_name,
                num_retry_uploads=3
            )
            print("✅")
            uploaded += 1
        except Exception as e:
            print(f"❌ Error: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print("✅ Upload Complete!")
    print(f"📤 Uploaded: {uploaded} images")
    if failed > 0:
        print(f"❌ Failed: {failed} images")
    print(f"\n🔗 View your dataset at:")
    print(f"   https://app.roboflow.com/{WORKSPACE_NAME}/{PROJECT_NAME}")
    print("=" * 60)


if __name__ == "__main__":
    upload_frames(
        frames_dir="data/frames_raw",
        batch_name="extracted_frames_batch_1"
    )

