"""
SAM-based Sheep Detection for Drone Footage
===========================================
Uses Meta's SAM2.1 (via Ultralytics) for precise segmentation with hybrid approach:
1. OpenCV for initial detection (fast, finds candidates)
2. SAM2.1 for precise segmentation (accurate, refines boundaries)
"""

import cv2
import numpy as np
import os
import torch
from datetime import datetime
from collections import defaultdict
from main import AdvancedSheepDetector


class SAM3SheepDetector:
    """
    Sheep detector using SAM2.1 for precise segmentation.
    Uses hybrid approach: OpenCV detection → SAM2.1 refinement
    """
    
    def __init__(self, model_path="sam2.1_b.pt", device="auto"):
        """
        Initialize SAM model (SAM2.1 - latest available via Ultralytics).
        
        Args:
            model_path: Path to SAM checkpoint (or model name for Ultralytics)
                       Options: sam2.1_l.pt, sam2.1_b.pt, sam2.1_s.pt, sam2.1_t.pt
            device: 'cuda', 'cpu', or 'auto'
        """
        # Set device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        print(f"🔧 Using device: {self.device}")
        
        # Try to load SAM via Ultralytics (SAM2.1 is latest available)
        try:
            from ultralytics import SAM
            print(f"📦 Loading SAM model: {model_path}...")
            print("💡 Note: Using SAM2.1 (latest available via Ultralytics)")
            self.model = SAM(model_path)
            self.use_ultralytics = True
            print("✅ SAM model loaded via Ultralytics!")
        except ImportError:
            print("❌ Ultralytics not found. Install with: pip install ultralytics")
            raise
        except Exception as e:
            print(f"❌ Error loading SAM: {e}")
            print("💡 Available models: sam2.1_l.pt, sam2.1_b.pt, sam2.1_s.pt, sam2.1_t.pt")
            print("   Or: sam2_l.pt, sam2_b.pt, sam2_s.pt, sam2_t.pt")
            print("   Or: sam_h.pt, sam_l.pt, sam_b.pt")
            raise
        
        # Tracking
        self.tracks = {}
        self.next_id = 1
        self.max_disappeared = 15
    
    def detect_with_prompts(self, frame, prompt_boxes):
        """
        Detect sheep using SAM with bounding box prompts.
        
        Args:
            frame: Input image (BGR format)
            prompt_boxes: List of [x1, y1, x2, y2] boxes as prompts
        
        Returns:
            List of detections with masks and boxes
        """
        if not prompt_boxes:
            return []
        
        try:
            # Run SAM with box prompts
            results = self.model.predict(frame, bboxes=prompt_boxes, verbose=False)
            
            detections = []
            if results and len(results) > 0:
                result = results[0]
                
                if result.boxes is not None and len(result.boxes) > 0:
                    # Get boxes and masks
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy() if hasattr(result.boxes, 'conf') else [0.9] * len(boxes)
                    
                    masks = None
                    if result.masks is not None:
                        masks = result.masks.data.cpu().numpy()
                    
                    for i, (box, conf) in enumerate(zip(boxes, confidences)):
                        x1, y1, x2, y2 = map(int, box)
                        
                        # Get mask if available
                        mask = None
                        if masks is not None and i < len(masks):
                            mask = masks[i]
                            # Convert to uint8 if needed
                            if mask.max() <= 1.0:
                                mask = (mask * 255).astype(np.uint8)
                            else:
                                mask = mask.astype(np.uint8)
                        
                        detections.append({
                            'bbox': [x1, y1, x2, y2],
                            'mask': mask,
                            'confidence': float(conf),
                            'center': (int((x1+x2)/2), int((y1+y2)/2)),
                            'area': (x2-x1) * (y2-y1)
                        })
            
            return detections
        
        except Exception as e:
            print(f"⚠️ Error in SAM3 detection: {e}")
            return []
    
    def track_detections(self, detections, max_distance=100):
        """
        Track detections across frames for consistent IDs.
        """
        if not detections:
            # Mark all tracks as disappeared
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
            # Initialize new tracks
            for det in detections:
                self.tracks[self.next_id] = {
                    'centroid': det['center'],
                    'disappeared': 0,
                    'age': 1
                }
                det['track_id'] = self.next_id
                self.next_id += 1
            return detections
        
        # Build distance matrix
        track_ids = list(self.tracks.keys())
        track_centroids = np.array([self.tracks[tid]['centroid'] for tid in track_ids])
        
        # Calculate distances
        distances = np.zeros((len(track_centroids), len(current_centroids)))
        for i, tc in enumerate(track_centroids):
            for j, cc in enumerate(current_centroids):
                distances[i, j] = np.sqrt((tc[0] - cc[0])**2 + (tc[1] - cc[1])**2)
        
        # Greedy matching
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
            
            # Match found
            track_id = track_ids[track_idx]
            self.tracks[track_id]['centroid'] = detections[det_idx]['center']
            self.tracks[track_id]['disappeared'] = 0
            self.tracks[track_id]['age'] += 1
            detections[det_idx]['track_id'] = track_id
            detections[det_idx]['track_age'] = self.tracks[track_id]['age']
            
            used_tracks.add(track_idx)
            used_dets.add(det_idx)
            distances[min_idx] = float('inf')
        
        # Create new tracks for unmatched detections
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
        
        # Remove old tracks
        tracks_to_remove = []
        for track_id in self.tracks:
            if track_id not in [d.get('track_id') for d in detections]:
                self.tracks[track_id]['disappeared'] += 1
                if self.tracks[track_id]['disappeared'] > self.max_disappeared:
                    tracks_to_remove.append(track_id)
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
        
        return detections


def detect_sheep_with_sam3(
    video_path: str,
    output_path: str = None,
    model_path: str = "sam2.1_b.pt",
    use_initial_detection: bool = True,
    show_preview: bool = True,
    save_output: bool = True,
    show_masks: bool = False,
    sam_process_interval: int = 5
):
    """
    Detect sheep using SAM2.1 with hybrid approach.
    
    Args:
        video_path: Path to input video
        model_path: Path to SAM model (or model name for Ultralytics)
                   Options: sam2.1_l.pt, sam2.1_b.pt, sam2.1_s.pt, sam2.1_t.pt
        use_initial_detection: Use OpenCV for initial detection, then refine with SAM
        show_preview: Show preview window
        save_output: Save output video
        show_masks: Show segmentation masks on output (slow, disabled by default)
        sam_process_interval: Process every Nth frame with SAM (5 = every 5th frame)
    """
    
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return
    
    print("🐑 SAM Sheep Detection System (Optimized)")
    print("=" * 60)
    print("🎯 Hybrid Approach:")
    print("   • OpenCV: Fast initial detection (finds candidates)")
    print("   • SAM2.1: Precise segmentation (refines boundaries)")
    print(f"⚡ Performance: Processing every {sam_process_interval} frame(s) with SAM")
    print(f"📹 Input: {video_path}")
    
    # Initialize SAM
    try:
        sam3_detector = SAM3SheepDetector(model_path)
    except Exception as e:
        print(f"❌ Failed to initialize SAM: {e}")
        return
    
    # Initialize OpenCV detector for initial detection
    initial_detector = None
    if use_initial_detection:
        try:
            initial_detector = AdvancedSheepDetector()
            print("✅ Using hybrid: OpenCV → SAM2.1")
        except Exception as e:
            print(f"⚠️ Could not load initial detector: {e}")
            print("   Using SAM only (will need manual prompts)")
            use_initial_detection = False
    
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
            output_path = f"output_sam3_{timestamp}.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        print(f"💾 Output: {output_path}")
    
    # Colors for visualization
    COLORS = [
        (0, 255, 0),      # Green
        (255, 165, 0),    # Orange
        (255, 0, 255),    # Magenta
        (0, 255, 255),    # Cyan
        (255, 255, 0),    # Yellow
        (255, 100, 100),  # Light red
        (100, 255, 100),  # Light green
        (100, 100, 255),  # Light blue
    ]
    
    frame_count = 0
    total_detections = 0
    max_sheep = 0
    all_track_ids = set()
    last_sam_detections = []  # Store last SAM detections for skipped frames
    
    # Warmup
    warmup_frames = 5
    print(f"\n🚀 Starting detection (warming up for {warmup_frames} frames)...")
    print("Press 'q' to quit\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Warmup period
        if frame_count <= warmup_frames and initial_detector:
            if show_preview:
                cv2.putText(frame, f"Initializing... {frame_count}/{warmup_frames}", 
                           (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.imshow('SAM Sheep Detection', frame)
                cv2.waitKey(1)
            continue
        
        # Determine if we should process this frame with SAM
        process_with_sam = (frame_count % sam_process_interval == 0)
        
        if process_with_sam:
            # Get initial detections from OpenCV (if using hybrid)
            prompt_boxes = None
            if use_initial_detection and initial_detector:
                initial_dets, _ = initial_detector.detect(frame)
                if initial_dets:
                    prompt_boxes = [det['bbox'] for det in initial_dets]
                    # Limit to top 20 detections (SAM is slow with many boxes)
                    if len(prompt_boxes) > 20:
                        # Sort by confidence if available, or just take first 20
                        prompt_boxes = prompt_boxes[:20]
            
            # Run SAM with prompts
            if prompt_boxes:
                detections = sam3_detector.detect_with_prompts(frame, prompt_boxes)
                last_sam_detections = detections.copy()  # Store for next frames
            else:
                detections = []
                last_sam_detections = []
            
            # Track detections
            detections = sam3_detector.track_detections(detections)
        else:
            # For skipped frames, use OpenCV detection and update tracking
            # This keeps the video smooth while SAM processes in background
            if use_initial_detection and initial_detector:
                initial_dets, _ = initial_detector.detect(frame)
                if initial_dets:
                    # Use OpenCV detections but maintain SAM tracking IDs
                    detections = []
                    for det in initial_dets:
                        # Try to match with last SAM detections by position
                        cx, cy = det['center']
                        matched = False
                        for sam_det in last_sam_detections:
                            sam_cx, sam_cy = sam_det['center']
                            distance = np.sqrt((cx - sam_cx)**2 + (cy - sam_cy)**2)
                            if distance < 50:  # Within 50 pixels
                                det['track_id'] = sam_det.get('track_id')
                                det['confidence'] = sam_det.get('confidence', 0.8)
                                matched = True
                                break
                        if not matched:
                            det['track_id'] = None
                            det['confidence'] = 0.7
                        detections.append(det)
                    
                    # Update tracking
                    detections = sam3_detector.track_detections(detections)
                else:
                    detections = []
            else:
                detections = []
        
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
            
            # Draw mask if available and enabled
            if show_masks and det.get('mask') is not None:
                mask = det['mask']
                if mask.shape[:2] != (frame_height, frame_width):
                    # Resize mask if needed
                    mask = cv2.resize(mask, (frame_width, frame_height))
                
                # Create colored mask overlay
                colored_mask = np.zeros_like(output_frame)
                mask_bool = mask > 128
                colored_mask[mask_bool] = color
                
                # Blend with frame (semi-transparent)
                output_frame = cv2.addWeighted(output_frame, 0.7, colored_mask, 0.3, 0)
            
            # Draw bounding box
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw center point
            cx, cy = det['center']
            cv2.circle(output_frame, (cx, cy), 5, color, -1)
            cv2.circle(output_frame, (cx, cy), 7, (255, 255, 255), 2)
            
            # Label
            label = f"Sheep #{track_id}"
            if confidence < 1.0:
                label += f" ({confidence:.0%})"
            
            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(output_frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(output_frame, label, (x1 + 3, y1 - 4), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # Info overlay
        overlay = output_frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 130), (0, 0, 0), -1)
        output_frame = cv2.addWeighted(overlay, 0.6, output_frame, 0.4, 0)
        
        # Add processing mode indicator
        mode_text = "SAM" if process_with_sam else "OpenCV"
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
        
        # Progress (show more frequently)
        if frame_count % 10 == 0 or process_with_sam:
            pct = (frame_count / total_frames) * 100
            mode = "SAM" if process_with_sam else "OpenCV"
            print(f"   {pct:.1f}% | Frame {frame_count} [{mode}] | Sheep: {sheep_count} | Max: {max_sheep} | Tracks: {len(all_track_ids)}")
        
        # Save
        if video_writer:
            video_writer.write(output_frame)
        
        # Preview (update more frequently for smooth playback)
        if show_preview:
            display = output_frame
            if display.shape[1] > 1280:
                scale = 1280 / display.shape[1]
                display = cv2.resize(display, None, fx=scale, fy=scale)
            
            cv2.imshow('SAM Sheep Detection - Press Q to quit', display)
            # Use waitKey(30) for ~30fps playback, or (1) for faster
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
    actual_frames = frame_count - warmup_frames
    print("\n" + "=" * 60)
    print("✅ Detection Complete!")
    print(f"📊 Frames processed: {actual_frames}")
    print(f"🐑 Maximum sheep in frame: {max_sheep}")
    print(f"🔢 Total detections: {total_detections}")
    if actual_frames > 0:
        print(f"📈 Average per frame: {total_detections / actual_frames:.1f}")
    print(f"🏷️  Unique sheep tracked: {len(all_track_ids)}")
    if save_output:
        print(f"💾 Saved to: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    # Configuration
    VIDEO_PATH = "videos/farm_drone2.mp4"
    
    # SAM model - Ultralytics will auto-download if not found
    # Options: "sam2.1_b.pt" (base, recommended for speed), "sam2.1_l.pt" (large, slower),
    #         "sam2.1_s.pt" (small), "sam2.1_t.pt" (tiny, fastest)
    MODEL_PATH = "sam2.1_b.pt"
    
    detect_sheep_with_sam3(
        video_path=VIDEO_PATH,
        output_path="output_sam_sheep.mp4",
        model_path=MODEL_PATH,
        use_initial_detection=True,  # Use OpenCV first, then SAM refines
        show_preview=True,
        save_output=True,
        show_masks=False,  # Disabled by default (masks are slow to render)
        sam_process_interval=5  # Process every 5th frame with SAM (adjust for speed)
    )

