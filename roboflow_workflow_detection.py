"""
Roboflow Workflow Sheep Detection
==================================
Uses Roboflow's cloud-based SAM3 workflow to detect sheep in video.
This uses the workflow you created in Roboflow that already works on your video.
"""

import cv2
import numpy as np
import os
import time
import tempfile
from datetime import datetime
from collections import defaultdict
from inference_sdk import InferenceHTTPClient
from src.config import get_roboflow_config


class RoboflowWorkflowDetector:
    """
    Detector using Roboflow's workflow API.
    """
    
    def __init__(self, api_key, workspace_name, workflow_id):
        """
        Initialize Roboflow workflow client.
        
        Args:
            api_key: Your Roboflow API key
            workspace_name: Your workspace name
            workflow_id: Your workflow ID
        """
        self.api_key = api_key
        self.workspace_name = workspace_name
        self.workflow_id = workflow_id
        
        print("🔗 Connecting to Roboflow...")
        self.client = InferenceHTTPClient(
            api_url="https://serverless.roboflow.com",
            api_key=api_key
        )
        print("✅ Connected to Roboflow!")
        
        # Tracking
        self.tracks = {}
        self.next_id = 1
        self.max_disappeared = 15
    
    def detect_frame(self, frame, frame_number=None):
        """
        Detect sheep in a single frame using Roboflow workflow.
        
        Args:
            frame: Input frame (BGR numpy array)
            frame_number: Frame number for logging
        
        Returns:
            List of detections with boxes and masks
        """
        detections = []
        
        try:
            # Save frame to temporary file
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
                tmp_path = tmp_file.name
                cv2.imwrite(tmp_path, frame)
            
            # Call Roboflow workflow
            result = self.client.run_workflow(
                workspace_name=self.workspace_name,
                workflow_id=self.workflow_id,
                images={
                    "image": tmp_path
                },
                use_cache=True  # Cache workflow definition for 15 minutes
            )
            
            # Clean up temp file
            os.unlink(tmp_path)
            
            # Debug: Print result structure (first time only) - disabled after fix
            # Uncomment below if you need to debug again
            # if frame_number == 5:
            #     print(f"\n🔍 Debug - Found {len(detections)} detections")
            
            # Parse results - try multiple formats
            predictions = []
            
            # Format 1: Result is a list (Roboflow workflow format)
            if isinstance(result, list) and len(result) > 0:
                first_item = result[0]
                if isinstance(first_item, dict):
                    # Check for nested predictions structure
                    if 'predictions' in first_item:
                        pred_data = first_item['predictions']
                        if isinstance(pred_data, dict) and 'predictions' in pred_data:
                            # Nested: result[0]['predictions']['predictions']
                            predictions = pred_data['predictions']
                        elif isinstance(pred_data, list):
                            predictions = pred_data
                    elif 'image' in first_item:
                        image_data = first_item['image']
                        if isinstance(image_data, dict) and 'predictions' in image_data:
                            predictions = image_data['predictions']
            
            # Format 2: Direct predictions
            elif isinstance(result, dict) and 'predictions' in result:
                pred_data = result['predictions']
                if isinstance(pred_data, dict) and 'predictions' in pred_data:
                    predictions = pred_data['predictions']
                elif isinstance(pred_data, list):
                    predictions = pred_data
            
            # Format 3: Nested in 'image'
            elif isinstance(result, dict) and 'image' in result:
                image_data = result['image']
                if isinstance(image_data, dict) and 'predictions' in image_data:
                    predictions = image_data['predictions']
                elif isinstance(image_data, list):
                    predictions = image_data
            
            # Format 4: Check for workflow-specific keys
            elif isinstance(result, dict):
                # Try common workflow output keys
                for key in ['output', 'results', 'detections', 'objects', 'annotations']:
                    if key in result:
                        predictions = result[key] if isinstance(result[key], list) else [result[key]]
                        break
            
            # Process predictions
            for pred in predictions:
                if not isinstance(pred, dict):
                    continue
                
                # Try different coordinate formats
                x, y, w, h = None, None, None, None
                
                # Format 1: Center + size
                if 'x' in pred and 'y' in pred:
                    x = int(pred['x'])
                    y = int(pred['y'])
                    w = int(pred.get('width', pred.get('w', 50)))
                    h = int(pred.get('height', pred.get('h', 50)))
                
                # Format 2: Bounding box corners
                elif 'x1' in pred or 'x_min' in pred:
                    x1 = int(pred.get('x1', pred.get('x_min', 0)))
                    y1 = int(pred.get('y1', pred.get('y_min', 0)))
                    x2 = int(pred.get('x2', pred.get('x_max', 0)))
                    y2 = int(pred.get('y2', pred.get('y_max', 0)))
                    x = (x1 + x2) // 2
                    y = (y1 + y2) // 2
                    w = x2 - x1
                    h = y2 - y1
                
                # Format 3: Bbox array [x1, y1, x2, y2]
                elif 'bbox' in pred:
                    bbox = pred['bbox']
                    if len(bbox) >= 4:
                        x1, y1, x2, y2 = bbox[:4]
                        x = (x1 + x2) // 2
                        y = (y1 + y2) // 2
                        w = x2 - x1
                        h = y2 - y1
                
                if x is not None and y is not None and w > 0 and h > 0:
                    # Convert center to corner coordinates
                    x1 = int(x - w / 2)
                    y1 = int(y - h / 2)
                    x2 = int(x + w / 2)
                    y2 = int(y + h / 2)
                    
                    confidence = float(pred.get('confidence', pred.get('conf', pred.get('score', 0.9))))
                    class_name = pred.get('class', pred.get('class_name', pred.get('label', 'sheep')))
                    
                    # Get mask if available
                    mask = None
                    if 'points' in pred or 'polygon' in pred or 'mask' in pred:
                        points = pred.get('points', pred.get('polygon', pred.get('mask')))
                        if points:
                            mask = self._create_mask_from_points(points, frame.shape[:2])
                    
                    detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'mask': mask,
                        'confidence': confidence,
                        'class': class_name,
                        'center': (int(x), int(y)),
                        'area': w * h
                    })
        
        except Exception as e:
            if frame_number:
                print(f"⚠️ Error processing frame {frame_number}: {e}")
            else:
                print(f"⚠️ Error: {e}")
        
        return detections
    
    def _create_mask_from_points(self, points, frame_shape):
        """Create mask from polygon points."""
        try:
            h, w = frame_shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            
            # Handle different point formats
            if isinstance(points, list):
                pts_array = []
                
                for pt in points:
                    if isinstance(pt, dict):
                        # Format: [{'x': 1602.0, 'y': 159.0}, ...]
                        if 'x' in pt and 'y' in pt:
                            pts_array.append([int(pt['x']), int(pt['y'])])
                    elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                        # Format: [[x, y], ...] or [(x, y), ...]
                        pts_array.append([int(pt[0]), int(pt[1])])
                
                if len(pts_array) > 0:
                    pts = np.array(pts_array, dtype=np.int32)
                    cv2.fillPoly(mask, [pts], 255)
            
            return mask
        except Exception as e:
            # Silently fail mask creation
            return None
    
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


def detect_sheep_roboflow_workflow(
    video_path: str,
    api_key: str,
    workspace_name: str,
    workflow_id: str,
    output_path: str = None,
    frame_interval: int = 5,
    show_preview: bool = True,
    save_output: bool = True,
    show_masks: bool = False
):
    """
    Detect sheep using Roboflow workflow API.
    
    Args:
        video_path: Path to input video
        api_key: Roboflow API key
        workspace_name: Workspace name
        workflow_id: Workflow ID
        output_path: Path for output video
        frame_interval: Process every Nth frame (1 = every frame, slower)
        show_preview: Show preview window
        save_output: Save output video
        show_masks: Show segmentation masks
    """
    
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return
    
    print("🐑 Roboflow Workflow Sheep Detection")
    print("=" * 60)
    print("☁️  Using Roboflow Cloud Workflow (SAM3)")
    print(f"📹 Input: {video_path}")
    print(f"⚡ Processing: Every {frame_interval} frame(s)")
    print(f"🔗 Workspace: {workspace_name}")
    print(f"🆔 Workflow: {workflow_id}")
    
    # Initialize detector
    try:
        detector = RoboflowWorkflowDetector(api_key, workspace_name, workflow_id)
    except Exception as e:
        print(f"❌ Failed to initialize: {e}")
        print("💡 Make sure you have:")
        print("   1. Installed: pip install inference-sdk")
        print("   2. Valid API key and credentials")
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
    
    # Calculate frames to process
    frames_to_process = total_frames // frame_interval
    print(f"📈 Will process ~{frames_to_process} frames via API")
    
    # Output setup
    video_writer = None
    if save_output:
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"output_roboflow_{timestamp}.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        print(f"💾 Output: {output_path}")
    
    # Colors
    COLORS = [
        (0, 255, 0), (255, 165, 0), (255, 0, 255), (0, 255, 255),
        (255, 255, 0), (255, 100, 100), (100, 255, 100), (100, 100, 255)
    ]
    
    frame_count = 0
    processed_count = 0
    total_detections = 0
    max_sheep = 0
    all_track_ids = set()
    last_detections = []
    
    print(f"\n🚀 Starting detection...")
    print("⚠️  Note: Processing via API may take time depending on internet speed")
    print("Press 'q' to quit\n")
    
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Determine if we process this frame
        process_frame = (frame_count % frame_interval == 0)
        
        if process_frame:
            processed_count += 1
            print(f"📤 Processing frame {frame_count}/{total_frames} via API...", end=' ', flush=True)
            
            frame_start = time.time()
            
            # Get detections from Roboflow
            detections = detector.detect_frame(frame, frame_number=frame_count)
            
            frame_time = time.time() - frame_start
            
            # Track detections
            detections = detector.track_detections(detections)
            
            last_detections = detections.copy()
            
        sheep_count = len(detections)
        # Count unique sheep (by track_id), not total detections
        unique_in_frame = len(set(d.get('track_id') for d in detections if 'track_id' in d))
        total_detections += sheep_count  # Keep for reference
        max_sheep = max(max_sheep, unique_in_frame)  # Use unique count for max
            
            print(f"✅ Found {sheep_count} sheep ({frame_time:.1f}s)")
        else:
            # For skipped frames, use last detections and update tracking
            detections = []
            for last_det in last_detections:
                det = last_det.copy()
                detections.append(det)
            
            detections = detector.track_detections(detections)
        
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
            
            # Draw mask if available
            if show_masks and det.get('mask') is not None:
                mask = det['mask']
                if mask.shape[:2] != (frame_height, frame_width):
                    mask = cv2.resize(mask, (frame_width, frame_height))
                
                colored_mask = np.zeros_like(output_frame)
                mask_bool = mask > 128
                colored_mask[mask_bool] = color
                output_frame = cv2.addWeighted(output_frame, 0.7, colored_mask, 0.3, 0)
            
            # Draw bounding box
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
        cv2.rectangle(overlay, (10, 10), (400, 150), (0, 0, 0), -1)
        output_frame = cv2.addWeighted(overlay, 0.6, output_frame, 0.4, 0)
        
        mode_text = "API" if process_frame else "Track"
        elapsed = time.time() - start_time
        avg_time = elapsed / processed_count if processed_count > 0 else 0
        eta = (total_frames - frame_count) / frame_interval * avg_time if avg_time > 0 else 0
        
        info_lines = [
            f"Frame: {frame_count}/{total_frames} [{mode_text}]",
            f"Sheep detected: {len(detections)}",
            f"Max in frame: {max_sheep}",
            f"Unique tracked: {len(all_track_ids)}",
            f"ETA: {int(eta/60)}m {int(eta%60)}s" if process_frame else ""
        ]
        
        y = 35
        for line in info_lines:
            if line:
                cv2.putText(output_frame, line, (20, y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                y += 25
        
        # Save
        if video_writer:
            video_writer.write(output_frame)
        
        # Preview
        if show_preview:
            display = output_frame
            if display.shape[1] > 1280:
                scale = 1280 / display.shape[1]
                display = cv2.resize(display, None, fx=scale, fy=scale)
            
            cv2.imshow('Roboflow Workflow Detection - Press Q to quit', display)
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
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print("✅ Detection Complete!")
    print(f"📊 Frames processed: {frame_count}")
    print(f"☁️  API calls made: {processed_count}")
    print(f"🐑 Maximum unique sheep in single frame: {max_sheep}")
    print(f"🔢 Total detections (all frames): {total_detections}")
    print(f"🏷️  Unique sheep tracked (across all frames): {len(all_track_ids)}")
    print(f"📝 NOTE: {len(all_track_ids)} is the actual unique sheep count")
    print(f"        (not {total_detections} which counts duplicates)")
    if frame_count > 0:
        print(f"📈 Average detections per frame: {total_detections / frame_count:.1f}")
    print(f"⏱️  Total time: {int(total_time/60)}m {int(total_time%60)}s")
    if processed_count > 0:
        print(f"⚡ Avg time per API call: {total_time/processed_count:.1f}s")
    if save_output:
        print(f"💾 Saved to: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    # Roboflow credentials (loaded from environment variables)
    API_KEY, WORKSPACE_NAME, WORKFLOW_ID = get_roboflow_config()
    
    # Video path
    VIDEO_PATH = "videos/farm_drone2.mp4"
    
    detect_sheep_roboflow_workflow(
        video_path=VIDEO_PATH,
        api_key=API_KEY,
        workspace_name=WORKSPACE_NAME,
        workflow_id=WORKFLOW_ID,
        output_path="output_roboflow_workflow.mp4",
        frame_interval=5,  # Process every 5th frame (1 = every frame, slower)
        show_preview=True,
        save_output=True,
        show_masks=False  # Set True to show masks if workflow provides them
    )

