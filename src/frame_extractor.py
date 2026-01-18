"""
Frame Extractor
===============
Extracts frames from drone videos for processing and labeling.
"""

import cv2
import os
from pathlib import Path


def extract_frames(video_path: str, output_dir: str = "data/frames_raw",
                   frame_interval: int = 10, max_frames: int = None):
    """
    Extract frames from video.
    
    Args:
        video_path: Path to video file
        output_dir: Output directory for frames
        frame_interval: Extract every Nth frame
        max_frames: Maximum frames to extract (None = all)
    """
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Could not open video")
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"📹 Extracting from: {os.path.basename(video_path)}")
    print(f"📊 Total frames: {total_frames} @ {fps:.1f}fps")
    print(f"💾 Saving to: {output_dir}/")
    
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        if frame_count % frame_interval == 0:
            filename = f"frame_{frame_count:06d}.jpg"
            filepath = os.path.join(output_dir, filename)
            cv2.imwrite(filepath, frame)
            saved_count += 1
            
            if saved_count % 10 == 0:
                print(f"   Saved {saved_count} frames...")
            
            if max_frames and saved_count >= max_frames:
                break
    
    cap.release()
    print(f"\n✅ Extracted {saved_count} frames to {output_dir}/")


if __name__ == "__main__":
    # Hardcoded path as requested
    extract_frames(
        video_path="videos/farm_drone.mp4",
        output_dir="data/frames_raw",
        frame_interval=10  # Extract every 10th frame
    )

