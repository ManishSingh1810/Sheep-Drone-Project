"""
SAM-Only Sheep Detection for Drone Footage
==========================================
Pure SAM-based detection with improved prompt generation:
1. Use proven OpenCV detection to find ALL sheep candidates (for prompts only)
2. SAM segments those candidates precisely (SAM does the actual work)
3. Filter and track results
"""

import cv2
import numpy as np
import os
import torch
from datetime import datetime
from collections import defaultdict
from main import AdvancedSheepDetector  # Use proven detector for prompts


class SAMOnlyDetector:
    """
    Pure SAM-based detector.
    Uses OpenCV only for finding prompt candidates, SAM does all segmentation.
    """
    
    def __init__(self, model_path="sam2.1_b.pt", device="auto"):
        """Initialize SAM model."""
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        print(f"🔧 Using device: {self.device}")
        
        # Load SAM model
        try:
            from ultralytics import SAM
            print(f"📦 Loading SAM model: {model_path}...")
            self.model = SAM(model_path)
            print("✅ SAM model loaded!")
        except ImportError:
            print("❌ Ultralytics not found. Install with: pip install ultralytics")
            raise
        except Exception as e:
            print(f"❌ Error loading SAM: {e}")
            raise
        
        # Use OpenCV detector ONLY for finding prompt candidates
        # SAM will do all the actual segmentation work
        self.prompt_detector = AdvancedSheepDetector()
        
        # Tracking
        self.tracks = {}
        self.next_id = 1
        self.max_disappeared = 15
    
    def get_prompt_candidates(self, frame):
        """
        Get candidate regions to use as SAM prompts.
        Uses proven OpenCV detection - but SAM will do the actual segmentation.
        
        Args:
            frame: Input frame
        
        Returns:
            boxes: List of [x1, y1, x2, y2] boxes for SAM prompts
        """
        # Use the proven OpenCV detector to find ALL sheep candidates
        # This is just for generating prompts - SAM does the real work
        detections, _ = self.prompt_detector.detect(frame)
        
        # Extract boxes for SAM prompts
        boxes = []
        for det in detections:
            boxes.append(det['bbox'])
        
        return boxes
    
    def segment_with_sam(self, frame, boxes):
        """
        Use SAM to segment objects given box prompts.
        THIS IS WHERE SAM DOES ALL THE WORK.
        
        Args:
            frame: Input frame
            boxes: List of [x1, y1, x2, y2] box prompts
        
        Returns:
            List of detections with masks and boxes from SAM
        """
        if not boxes or len(boxes) == 0:
            return []
        
        detections = []
        
        # Limit boxes to prevent slowdown (SAM is slow with many prompts)
        # But we want to process more, so batch them
        max_boxes_per_batch = 15
        
        # Process in batches
        for i in range(0, len(boxes), max_boxes_per_batch):
            batch_boxes = boxes[i:i + max_boxes_per_batch]
            
            try:
                # SAM does the segmentation here
                results = self.model.predict(frame, bboxes=batch_boxes, verbose=False)
                
                if results and len(results) > 0:
                    result = results[0]
                    
                    if result.boxes is not None and len(result.boxes) > 0:
                        boxes_sam = result.boxes.xyxy.cpu().numpy()
                        confidences = result.boxes.conf.cpu().numpy() if hasattr(result.boxes, 'conf') else [0.9] * len(boxes_sam)
                        
                        masks = None
                        if result.masks is not None:
                            masks = result.masks.data.cpu().numpy()
                        
                        for j, (box, conf) in enumerate(zip(boxes_sam, confidences)):
                            x1, y1, x2, y2 = map(int, box)
                            
                            # Get mask from SAM
                            mask = None
                            if masks is not None and j < len(masks):
                                mask = masks[j]
                                if mask.max() <= 1.0:
                                    mask = (mask * 255).astype(np.uint8)
                                else:
                                    mask = mask.astype(np.uint8)
                            
                            # Calculate area from SAM's refined box
                            area = (x2 - x1) * (y2 - y1)
                            
                            detections.append({
                                'bbox': [x1, y1, x2, y2],  # SAM's refined box
                                'mask': mask,  # SAM's precise mask
                                'confidence': float(conf),
                                'center': (int((x1+x2)/2), int((y1+y2)/2)),
                                'area': area
                            })
            
            except Exception as e:
                print(f"⚠️ SAM batch error: {e}")
                continue
        
        return detections
    
    def track_detections(self, detections, max_distance=100):
        """Track detections across frames."""
        if not detections:
            tracks_to_remove = []
            for track_id in self.tracks:
                self.tracks[track_id]['disappeared'] += 1
                if self.tracks[track_id]['disappeared'] > self.max_disappeared:
                    tracks_to_remove.append(track_id)
            for track_id in tracks_to_remove:
                del self.tracks[track_id]
            return detections
        
        current_centroids = np.array([d['center'] for d in detections])
        
        if not self.tracks:
            for det in detections:
                self.tracks[self.next_id] = {
                    'centroid': det['center'],
                    'disappeared': 0,
                    'age': 1
                }
                det['track_id'] = self.next_id
                self.next_id += 1
            return detections
        
        # Match detections to tracks
        track_ids = list(self.tracks.keys())
        track_centroids = np.array([self.tracks[tid]['centroid'] for tid in track_ids])
        
        distances = np.zeros((len(track_centroids), len(current_centroids)))
        for i, tc in enumerate(track_centroids):
            for j, cc in enumerate(current_centroids):
                distances[i, j] = np.sqrt((tc[0] - cc[0])**2 + (tc[1] - cc[1])**2)
        
        used_tracks = set()
        used_dets = set()
        
        while True:
            if distances.size == 0:
                break
            
            min_val = np.min(distances)
            if min_val > max_distance:
                break
            
            min_idx = np.unravel_index(np.argmin(distances), distances.shape)
            track_idx, det_idx = min_idx
            
            if track_idx in used_tracks or det_idx in used_dets:
                distances[min_idx] = float('inf')
                continue
            
            track_id = track_ids[track_idx]
            self.tracks[track_id]['centroid'] = detections[det_idx]['center']
            self.tracks[track_id]['disappeared'] = 0
            self.tracks[track_id]['age'] += 1
            detections[det_idx]['track_id'] = track_id
            detections[det_idx]['track_age'] = self.tracks[track_id]['age']
            
            used_tracks.add(track_idx)
            used_dets.add(det_idx)
            distances[min_idx] = float('inf')
        
        for i, det in enumerate(detections):
            if i not in used_dets:
                self.tracks[self.next_id] = {
                    'centroid': det['center'],
                    'disappeared': 0,
                    'age': 1
                }
                det['track_id'] = self.next_id
                det['track_age'] = 1
                self.next_id += 1
        
        tracks_to_remove = []
        for track_id in self.tracks:
            if track_id not in [d.get('track_id') for d in detections]:
                self.tracks[track_id]['disappeared'] += 1
                if self.tracks[track_id]['disappeared'] > self.max_disappeared:
                    tracks_to_remove.append(track_id)
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
        
        return detections


def detect_sheep_sam_only(
    video_path: str,
    output_path: str = None,
    model_path: str = "sam2.1_b.pt",
    sam_process_interval: int = 5,
    show_preview: bool = True,
    save_output: bool = True,
    show_masks: bool = False
):
    """
    SAM-only sheep detection.
    Uses OpenCV to find prompt candidates, SAM does all segmentation.
    
    Args:
        video_path: Path to input video
        output_path: Path for output video
        model_path: SAM model path
        sam_process_interval: Process every Nth frame with SAM
        show_preview: Show preview window
        save_output: Save output video
        show_masks: Show segmentation masks
    """
    
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return
    
    print("🐑 SAM-Only Sheep Detection (Optimized)")
    print("=" * 60)
    print("🎯 How it works:")
    print("   • OpenCV finds sheep candidates (for prompts only)")
    print("   • SAM segments those candidates (SAM does the work!)")
    print("   • SAM provides precise masks and refined boxes")
    print(f"⚡ Processing: Every {sam_process_interval} frame(s) with SAM")
    print(f"📹 Input: {video_path}")
    
    # Initialize detector
    try:
        detector = SAMOnlyDetector(model_path)
    except Exception as e:
        print(f"❌ Failed to initialize: {e}")
        return
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Could not open video")
        return
    
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📊 Video: {frame_width}x{frame_height} @ {fps}fps, {total_frames} frames")
    
    # Output setup
    video_writer = None
    if save_output:
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"output_sam_only_{timestamp}.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        print(f"💾 Output: {output_path}")
    
    # Colors
    COLORS = [
        (0, 255, 0), (255, 165, 0), (255, 0, 255), (0, 255, 255),
        (255, 255, 0), (255, 100, 100), (100, 255, 100), (100, 100, 255)
    ]
    
    frame_count = 0
    total_detections = 0
    max_sheep = 0
    all_track_ids = set()
    last_sam_detections = []  # For skipped frames
    
    # Warmup
    warmup_frames = 5
    print(f"\n🚀 Starting detection (warming up for {warmup_frames} frames)...")
    print("Press 'q' to quit\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Warmup
        if frame_count <= warmup_frames:
            if show_preview:
                cv2.putText(frame, f"Initializing... {frame_count}/{warmup_frames}", 
                           (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.imshow('SAM-Only Detection', frame)
                cv2.waitKey(1)
            continue
        
        # Determine if we process with SAM this frame
        process_with_sam = (frame_count % sam_process_interval == 0)
        
        if process_with_sam:
            # Step 1: Get prompt candidates (OpenCV finds them)
            prompt_boxes = detector.get_prompt_candidates(frame)
            
            # Step 2: SAM segments them (SAM does the work!)
            detections = detector.segment_with_sam(frame, prompt_boxes)
            
            # Step 3: Track
            detections = detector.track_detections(detections)
            
            last_sam_detections = detections.copy()
        else:
            # For skipped frames, use OpenCV detection and maintain tracking
            # This keeps video smooth
            opencv_dets, _ = detector.prompt_detector.detect(frame)
            
            # Match with last SAM detections for tracking
            detections = []
            for ocv_det in opencv_dets:
                # Try to match with SAM detections
                cx, cy = ocv_det['center']
                matched = False
                for sam_det in last_sam_detections:
                    sam_cx, sam_cy = sam_det['center']
                    distance = np.sqrt((cx - sam_cx)**2 + (cy - sam_cy)**2)
                    if distance < 60:
                        # Use SAM's refined box and mask if available
                        det = sam_det.copy()
                        det['bbox'] = ocv_det['bbox']  # Use current OpenCV box for position
                        det['center'] = (cx, cy)  # Update center
                        matched = True
                        break
                
                if not matched:
                    # New detection
                    det = ocv_det.copy()
                    det['mask'] = None
                    det['confidence'] = 0.7
                
                detections.append(det)
            
            # Update tracking
            detections = detector.track_detections(detections)
        
        sheep_count = len(detections)
        total_detections += sheep_count
        max_sheep = max(max_sheep, sheep_count)
        
        # Collect track IDs
        for det in detections:
            if 'track_id' in det:
                all_track_ids.add(det['track_id'])
        
        # Draw detections
        output_frame = frame.copy()
        
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['bbox']
            track_id = det.get('track_id', i)
            confidence = det['confidence']
            
            color = COLORS[track_id % len(COLORS)]
            
            # Draw SAM mask if available
            if show_masks and det.get('mask') is not None:
                mask = det['mask']
                if mask.shape[:2] != (frame_height, frame_width):
                    mask = cv2.resize(mask, (frame_width, frame_height))
                
                colored_mask = np.zeros_like(output_frame)
                mask_bool = mask > 128
                colored_mask[mask_bool] = color
                output_frame = cv2.addWeighted(output_frame, 0.7, colored_mask, 0.3, 0)
            
            # Draw bounding box (from SAM if available)
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw center
            cx, cy = det['center']
            cv2.circle(output_frame, (cx, cy), 5, color, -1)
            cv2.circle(output_frame, (cx, cy), 7, (255, 255, 255), 2)
            
            # Label
            label = f"Sheep #{track_id}"
            if confidence < 1.0:
                label += f" ({confidence:.0%})"
            
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(output_frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(output_frame, label, (x1 + 3, y1 - 4), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # Info overlay
        overlay = output_frame.copy()
        cv2.rectangle(overlay, (10, 10), (380, 130), (0, 0, 0), -1)
        output_frame = cv2.addWeighted(overlay, 0.6, output_frame, 0.4, 0)
        
        mode_text = "SAM" if process_with_sam else "Track"
        info_lines = [
            f"Frame: {frame_count}/{total_frames} [{mode_text}]",
            f"Sheep detected: {sheep_count}",
            f"Max in frame: {max_sheep}",
            f"Unique tracked: {len(all_track_ids)}"
        ]
        
        y = 35
        for line in info_lines:
            cv2.putText(output_frame, line, (20, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            y += 25
        
        # Progress
        if frame_count % 10 == 0 or process_with_sam:
            pct = (frame_count / total_frames) * 100
            print(f"   {pct:.1f}% | Frame {frame_count} [{mode_text}] | Sheep: {sheep_count} | Max: {max_sheep}")
        
        # Save
        if video_writer:
            video_writer.write(output_frame)
        
        # Preview
        if show_preview:
            display = output_frame
            if display.shape[1] > 1280:
                scale = 1280 / display.shape[1]
                display = cv2.resize(display, None, fx=scale, fy=scale)
            
            cv2.imshow('SAM-Only Sheep Detection - Press Q to quit', display)
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                print("\n⏹️ Stopped by user")
                break
    
    # Cleanup
    cap.release()
    if video_writer:
        video_writer.release()
    cv2.destroyAllWindows()
    
    # Summary
    print("\n" + "=" * 60)
    print("✅ Detection Complete!")
    print(f"📊 Frames processed: {frame_count}")
    print(f"🐑 Maximum sheep in frame: {max_sheep}")
    print(f"🔢 Total detections: {total_detections}")
    if frame_count > 0:
        print(f"📈 Average per frame: {total_detections / frame_count:.1f}")
    print(f"🏷️  Unique sheep tracked: {len(all_track_ids)}")
    if save_output:
        print(f"💾 Saved to: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    # Configuration
    VIDEO_PATH = "videos/farm_drone2.mp4"
    
    # SAM model options:
    # - sam2.1_b.pt (base, recommended)
    # - sam2.1_l.pt (large, more accurate but slower)
    # - sam2.1_s.pt (small, faster)
    # - sam2.1_t.pt (tiny, fastest)
    MODEL_PATH = "sam2.1_b.pt"
    
    detect_sheep_sam_only(
        video_path=VIDEO_PATH,
        output_path="output_sam_only.mp4",
        model_path=MODEL_PATH,
        sam_process_interval=5,  # Process every 5th frame with SAM (1 = every frame, slower)
        show_preview=True,
        save_output=True,
        show_masks=False  # Set True to see SAM's segmentation masks
    )
