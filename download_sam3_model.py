"""
Download SAM3 Model
==================
Helper script to download the SAM3 model file.
"""

import os
import urllib.request
import sys
from pathlib import Path

SAM3_MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam3.pt"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "sam3.pt")


def download_sam3_model():
    """Download SAM3 model from Ultralytics assets."""
    print("🐑 SAM3 Model Downloader")
    print("=" * 60)
    
    # Create models directory
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"📁 Model directory: {MODEL_DIR}")
    
    # Check if model already exists
    if os.path.exists(MODEL_PATH):
        file_size = os.path.getsize(MODEL_PATH) / (1024 * 1024)
        print(f"✅ Model already exists: {MODEL_PATH} ({file_size:.1f} MB)")
        response = input("   Download again? (y/N): ").strip().lower()
        if response != 'y':
            print("   Skipping download.")
            return
        os.remove(MODEL_PATH)
    
    print(f"📥 Downloading SAM3 model from: {SAM3_MODEL_URL}")
    print("   This may take a few minutes...")
    print()
    
    try:
        def progress_hook(count, block_size, total_size):
            percent = int(count * block_size * 100 / total_size)
            size_mb = total_size / (1024 * 1024)
            downloaded_mb = count * block_size / (1024 * 1024)
            print(f"\r   Progress: {percent}% ({downloaded_mb:.1f}/{size_mb:.1f} MB)", end='', flush=True)
        
        urllib.request.urlretrieve(SAM3_MODEL_URL, MODEL_PATH, progress_hook)
        print()
        print()
        
        # Verify download
        if os.path.exists(MODEL_PATH):
            file_size = os.path.getsize(MODEL_PATH) / (1024 * 1024)
            print(f"✅ Download complete!")
            print(f"📦 Model saved to: {MODEL_PATH}")
            print(f"📊 File size: {file_size:.1f} MB")
        else:
            print("❌ Error: Model file not found after download")
            sys.exit(1)
    
    except Exception as e:
        print(f"\n❌ Error downloading model: {e}")
        print()
        print("💡 Alternative: Download manually from:")
        print("   https://github.com/ultralytics/assets/releases/download/v8.3.0/sam3.pt")
        print(f"   Save to: {MODEL_PATH}")
        sys.exit(1)


if __name__ == "__main__":
    download_sam3_model()

