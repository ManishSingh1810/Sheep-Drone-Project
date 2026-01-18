"""
Extract Images from Video
=========================
Utility to extract frames from drone video as individual images.
Useful for image-based processing.
"""

import cv2
import os
from pathlib import Path


def extract_frames(video_path: str, output_folder: str = "drone_images", 
                   frame_interval: int = 10, max_frames: int = None):
    """
    Extract frames from video as images.
    
    Args:
        video_path: Path to video file
        output_folder: Folder to save images
        frame_interval: Extract every Nth frame (1 = every frame)
        max_frames: Maximum number of frames to extract (None = all)
    """
    
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return
    
    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    
    print(f"📹 Extracting frames from: {video_path}")
    print(f"💾 Saving to: {output_folder}/")
    print(f"⚡ Extracting every {frame_interval} frame(s)")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Could not open video")
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"📊 Video: {total_frames} frames @ {fps}fps")
    
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Extract every Nth frame
        if frame_count % frame_interval == 0:
            # Save frame
            filename = f"frame_{frame_count:06d}.jpg"
            filepath = os.path.join(output_folder, filename)
            cv2.imwrite(filepath, frame)
            saved_count += 1
            
            if saved_count % 10 == 0:
                print(f"   Saved {saved_count} images...")
            
            # Check max frames limit
            if max_frames and saved_count >= max_frames:
                break
    
    cap.release()
    
    print(f"\n✅ Extraction complete!")
    print(f"📸 Saved {saved_count} images to {output_folder}/")
    print(f"📊 Extracted from {frame_count} total frames")


if __name__ == "__main__":
    # Configuration
    VIDEO_PATH = "videos/farm_drone2.mp4"
    OUTPUT_FOLDER = "drone_images"
    
    # Extract every 10th frame (adjust as needed)
    # For more images, use smaller interval (e.g., 5)
    # For fewer images, use larger interval (e.g., 30)
    extract_frames(
        video_path=VIDEO_PATH,
        output_folder=OUTPUT_FOLDER,
        frame_interval=10,  # Every 10th frame
        max_frames=None  # Extract all (or set limit like 50)
    )

