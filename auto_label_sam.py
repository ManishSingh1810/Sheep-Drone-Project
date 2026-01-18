import cv2
import numpy as np
import os
from ultralytics import SAM
from main import AdvancedSheepDetector
import torch
from tqdm import tqdm

def auto_label_video(
    video_path,
    output_dir="dataset",
    model_size="sam2.1_l.pt",  # Using SAM2.1 (latest available via Ultralytics)
    frame_interval=5,
    conf_threshold=0.5
):
    """
    Auto-label a video using a hybrid approach:
    1. Use AdvancedSheepDetector (Color+Motion) to find candidate regions (sheep).
    2. Use SAM2.1 to generate precise segmentation masks/boxes for those regions.
    3. Save in YOLO format for Roboflow training.
    """
    
    # 1. Setup paths
    images_dir = os.path.join(output_dir, "images")
    labels_dir = os.path.join(output_dir, "labels")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    
    print(f"Loading SAM model: {model_size}...")
    print("💡 Note: SAM2.1 model will be auto-downloaded if not found")
    model = SAM(model_size)
    
    print("Initializing Heuristic Detector...")
    detector = AdvancedSheepDetector()
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    frame_count = 0
    saved_count = 0
    
    # Warmup detector
    print("Warming up detector...")
    for _ in range(30):
        ret, frame = cap.read()
        if not ret: break
        detector.detect(frame)
        frame_count += 1
    
    pbar = tqdm(total=total_frames - 30)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        pbar.update(1)
        
        # Process every Nth frame to ensure variety
        if frame_count % frame_interval != 0:
            continue
            
        # 1. Get candidate boxes from Heuristic Detector
        detections, _ = detector.detect(frame)
        
        if not detections:
            continue
            
        # Prepare boxes for SAM [x1, y1, x2, y2]
        bboxes = [d['bbox'] for d in detections]
        
        if not bboxes:
            continue
            
        # 2. Use SAM2.1 with prompt boxes
        # Note: Ultralytics SAM predict with bboxes arg works best
        results = model.predict(frame, bboxes=bboxes, verbose=False)
        
        # 3. Save Data
        if results and len(results) > 0:
            result = results[0]
            
            # Save Image
            filename = f"frame_{frame_count:06d}"
            img_path = os.path.join(images_dir, f"{filename}.jpg")
            cv2.imwrite(img_path, frame)
            
            # Save Label (YOLO format: class x_center y_center width height)
            label_path = os.path.join(labels_dir, f"{filename}.txt")
            
            h, w = frame.shape[:2]
            
            with open(label_path, 'w') as f:
                # Iterate through SAM results (masks/boxes)
                # SAM might return multiple masks per box or one.
                # We'll use the boxes returned by SAM (refined) or original?
                # Ultralytics results.boxes contains the final boxes.
                
                if result.boxes is not None:
                    for i, box in enumerate(result.boxes.xywhn):
                        # class is 0 (sheep)
                        xc, yc, bw, bh = box.tolist()
                        
                        # Write to file
                        f.write(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
                        
            saved_count += 1
            
    pbar.close()
    cap.release()
    print(f"\nDone! Processed {frame_count} frames.")
    print(f"Saved {saved_count} labeled images to {output_dir}")

if __name__ == "__main__":
    # Use the video found in directory
    VIDEO_PATH = "videos/farm_drone2.mp4"
    if not os.path.exists(VIDEO_PATH):
        # Fallback search
        import glob
        vids = glob.glob("videos/*.mp4")
        if vids:
            VIDEO_PATH = vids[0]
    
    if os.path.exists(VIDEO_PATH):
        auto_label_video(VIDEO_PATH)
    else:
        print("Video not found!")
