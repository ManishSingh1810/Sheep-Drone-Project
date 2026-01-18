"""
Advanced Aerial Sheep Detection for Drone Footage
==================================================
Features:
- Motion detection (only moving objects = likely sheep)
- Temporal consistency (track objects across frames)
- Multi-factor confidence scoring
- Better shape analysis
- Smoothed tracking to reduce flickering
- False positive filtering
"""

from itertools import filterfalse
import cv2
import numpy as np
import os
from datetime import datetime
from collections import defaultdict, deque


class AdvancedSheepDetector:
    """
    Robust sheep detector combining multiple detection methods
    with motion analysis and temporal consistency.
    """
    
    def __init__(self):
        # Motion detection
        self.prev_frame = None
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300,
            varThreshold=25,
            detectShadows=False
        )
        
        # Tracking
        self.tracks = {}
        self.next_id = 1
        self.max_disappeared = 30  # Frames before losing track (increased for drone movement)
        self.velocity_history = {}  # Track velocity for prediction
        self.velocity_history = {}  # Track velocity for prediction
        
        # Detection history for temporal consistency
        self.detection_grid = None  # Grid-based detection history
        self.grid_cell_size = 30
        self.heat_map = None
        
        # Frame history for smoothing
        self.frame_detections = deque(maxlen=5)
        
        # Learned background (areas that are always "detected" = false positives)
        self.static_mask = None
        self.static_frame_count = 0
        self.static_threshold = 30  # Frames to consider something static
        
    def detect_motion(self, frame: np.ndarray) -> np.ndarray:
        """
        Detect moving objects using frame differencing and background subtraction.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Method 1: Background subtraction
        fg_mask = self.bg_subtractor.apply(frame)
        
        # Method 2: Frame differencing
        diff_mask = np.zeros_like(gray)
        if self.prev_frame is not None:
            diff = cv2.absdiff(gray, self.prev_frame)
            _, diff_mask = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)
            
            # Dilate to connect nearby motion
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            diff_mask = cv2.dilate(diff_mask, kernel, iterations=2)
        
        self.prev_frame = gray.copy()
        
        # Combine both motion masks
        motion_mask = cv2.bitwise_or(fg_mask, diff_mask)
        
        # Clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel)
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel)
        
        # Dilate motion areas to capture full objects
        motion_mask = cv2.dilate(motion_mask, kernel, iterations=3)
        
        return motion_mask
    
    def detect_by_color(self, frame: np.ndarray) -> np.ndarray:
        """
        Detect potential sheep by color (white/light colored objects).
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        
        # White detection (multiple ranges for different lighting)
        masks = []
        
        # Pure white
        masks.append(cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 40, 255])))
        
        # Off-white / cream
        masks.append(cv2.inRange(hsv, np.array([0, 0, 170]), np.array([180, 60, 255])))
        
        # Light gray (some sheep)
        masks.append(cv2.inRange(hsv, np.array([0, 0, 140]), np.array([180, 50, 220])))
        
        # Cream/beige sheep
        masks.append(cv2.inRange(hsv, np.array([15, 20, 160]), np.array([35, 70, 255])))
        
        # LAB lightness (catches bright objects)
        l_channel = lab[:, :, 0]
        _, lab_mask = cv2.threshold(l_channel, 175, 255, cv2.THRESH_BINARY)
        masks.append(lab_mask)
        
        # Combine all white/light masks
        color_mask = masks[0]
        for m in masks[1:]:
            color_mask = cv2.bitwise_or(color_mask, m)
        
        # Remove green (grass)
        green_lower = np.array([25, 25, 25])
        green_upper = np.array([95, 255, 255])
        green_mask = cv2.inRange(hsv, green_lower, green_upper)
        
        # Remove brown (dirt/soil)
        brown_lower = np.array([5, 40, 20])
        brown_upper = np.array([25, 255, 180])
        brown_mask = cv2.inRange(hsv, brown_lower, brown_upper)
        
        # Remove blue (sky/water reflections)
        blue_lower = np.array([90, 30, 30])
        blue_upper = np.array([130, 255, 255])
        blue_mask = cv2.inRange(hsv, blue_lower, blue_upper)
        
        # Subtract non-sheep colors
        exclusion_mask = cv2.bitwise_or(green_mask, brown_mask)
        exclusion_mask = cv2.bitwise_or(exclusion_mask, blue_mask)
        color_mask = cv2.bitwise_and(color_mask, cv2.bitwise_not(exclusion_mask))
        
        # Clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel)
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)
        
        return color_mask
    
    def analyze_texture(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Analyze texture - sheep wool has distinctive texture.
        Smooth uniform areas (like white rocks) get filtered.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate local variance (texture measure)
        blur = cv2.GaussianBlur(gray.astype(np.float32), (15, 15), 0)
        sq_blur = cv2.GaussianBlur((gray.astype(np.float32))**2, (15, 15), 0)
        variance = sq_blur - blur**2
        variance = np.clip(variance, 0, 255).astype(np.uint8)
        
        # Areas with some texture (not perfectly smooth)
        _, texture_mask = cv2.threshold(variance, 10, 255, cv2.THRESH_BINARY)
        
        # Combine with color mask - require BOTH color AND some texture
        # But don't be too strict (dilate texture mask)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
        texture_mask = cv2.dilate(texture_mask, kernel, iterations=2)
        
        return cv2.bitwise_and(mask, texture_mask)
    
    def update_static_detection(self, color_mask: np.ndarray):
        """
        Track areas that are ALWAYS detected - these are likely false positives
        (static white objects like rocks, buildings).
        """
        h, w = color_mask.shape
        
        if self.static_mask is None:
            self.static_mask = np.zeros((h, w), dtype=np.float32)
        
        # Increment counter for detected areas
        detected = (color_mask > 0).astype(np.float32)
        self.static_mask = self.static_mask * 0.95 + detected * 0.05
        
        self.static_frame_count += 1
    
    def get_static_filter(self) -> np.ndarray:
        """
        Return mask of likely static (false positive) areas.
        """
        if self.static_mask is None or self.static_frame_count < self.static_threshold:
            return None
        
        # Areas detected >80% of the time are likely static
        _, static = cv2.threshold(self.static_mask, 0.8, 1.0, cv2.THRESH_BINARY)
        return (static * 255).astype(np.uint8)
    
    def find_sheep(self, mask: np.ndarray, frame_shape: tuple,
                   min_area: int = 40, max_area: int = 12000) -> list:
        """
        Find contours and filter by sheep-like characteristics.
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Size filter
            if area < min_area or area > max_area:
                continue
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Aspect ratio (sheep are roughly 0.5 to 2.5 from above)
            aspect = float(w) / h if h > 0 else 0
            if aspect < 0.25 or aspect > 4.0:
                continue
            
            # Solidity (how filled the shape is)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            if solidity < 0.35:
                continue
            
            # Circularity
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
            
            # Centroid
            M = cv2.moments(contour)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx, cy = x + w // 2, y + h // 2
            
            # Calculate confidence
            confidence = self.calculate_confidence(
                area, aspect, solidity, circularity, 
                has_motion=True  # Will be updated later
            )
            
            detections.append({
                'bbox': [x, y, x + w, y + h],
                'center': (cx, cy),
                'area': area,
                'confidence': confidence,
                'contour': contour,
                'aspect': aspect,
                'solidity': solidity,
                'circularity': circularity
            })
        
        return detections
    
    def calculate_confidence(self, area, aspect, solidity, circularity, has_motion=True):
        """
        Multi-factor confidence scoring.
        """
        confidence = 0.4  # Base
        
        # Motion bonus (moving = likely sheep)
        if has_motion:
            confidence += 0.2
        
        # Size score
        if 80 < area < 3000:
            confidence += 0.15
        elif 40 < area < 8000:
            confidence += 0.08
        
        # Aspect ratio score
        if 0.6 < aspect < 2.0:
            confidence += 0.1
        elif 0.4 < aspect < 3.0:
            confidence += 0.05
        
        # Solidity score
        if solidity > 0.65:
            confidence += 0.1
        elif solidity > 0.5:
            confidence += 0.05
        
        # Circularity score
        if circularity > 0.5:
            confidence += 0.05
        
        return min(confidence, 0.99)
    
    def apply_motion_filter(self, detections: list, motion_mask: np.ndarray, 
                           motion_threshold: float = 0.15) -> list:
        """
        Filter detections based on motion - prefer moving objects.
        """
        filtered = []
        
        for det in detections:
            x1, y1, x2, y2 = map(int, det['bbox'])
            
            # Get motion in detection region
            region = motion_mask[y1:y2, x1:x2]
            if region.size == 0:
                continue
            
            motion_ratio = np.sum(region > 0) / region.size
            
            # Add motion info
            det['has_motion'] = motion_ratio > motion_threshold
            det['motion_ratio'] = motion_ratio
            
            # Boost confidence for moving objects
            if det['has_motion']:
                det['confidence'] = min(det['confidence'] + 0.15, 0.99)
            else:
                # Don't completely reject static objects (sheep do stand still)
                # But lower confidence
                det['confidence'] *= 0.7
            
            # Only include if confidence still reasonable
            if det['confidence'] > 0.3:
                filtered.append(det)
        
        return filtered
    
    def apply_static_filter(self, detections: list, static_mask: np.ndarray) -> list:
        """
        Remove detections that are in known static (false positive) areas.
        """
        if static_mask is None:
            return detections
        
        filtered = []
        for det in detections:
            cx, cy = det['center']
            
            # Check if center is in static area
            if 0 <= cy < static_mask.shape[0] and 0 <= cx < static_mask.shape[1]:
                if static_mask[cy, cx] > 0:
                    # In static area - likely false positive
                    # But allow if has strong motion
                    if det.get('has_motion', False) and det.get('motion_ratio', 0) > 0.3:
                        filtered.append(det)
                    continue
            
            filtered.append(det)
        
        return filtered
    
    def track_detections(self, detections: list, max_distance: int = 200) -> list:
        """
        Track detections across frames for consistent IDs.
        Uses velocity prediction and adaptive distance for camera movement.
        """
        # Handle disappeared tracks
        tracks_to_remove = []
        for track_id in self.tracks:
            self.tracks[track_id]['disappeared'] += 1
            if self.tracks[track_id]['disappeared'] > self.max_disappeared:
                tracks_to_remove.append(track_id)
                if track_id in self.velocity_history:
                    del self.velocity_history[track_id]
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
        
        if not detections:
            return detections
        
        current_centroids = np.array([d['center'] for d in detections])
        
        if not self.tracks:
            # Initialize new tracks
            for i, det in enumerate(detections):
                self.tracks[self.next_id] = {
                    'centroid': det['center'],
                    'smoothed_centroid': det['center'],
                    'disappeared': 0,
                    'age': 1,
                    'detections': 1
                }
                self.velocity_history[self.next_id] = (0, 0)  # Initialize velocity
                det['track_id'] = self.next_id
                det['track_age'] = 1
                self.next_id += 1
            return detections
        
        # Build distance matrix with velocity prediction
        track_ids = list(self.tracks.keys())
        predicted_centroids = []
        
        for tid in track_ids:
            # Predict next position using velocity
            smoothed = self.tracks[tid]['smoothed_centroid']
            velocity = self.velocity_history.get(tid, (0, 0))
            predicted = (
                int(smoothed[0] + velocity[0]),
                int(smoothed[1] + velocity[1])
            )
            predicted_centroids.append(predicted)
        
        predicted_centroids = np.array(predicted_centroids)
        
        # Calculate distances using predicted positions
        distances = np.zeros((len(predicted_centroids), len(current_centroids)))
        for i, pc in enumerate(predicted_centroids):
            for j, cc in enumerate(current_centroids):
                distances[i, j] = np.sqrt((pc[0] - cc[0])**2 + (pc[1] - cc[1])**2)
        
        # Adaptive distance threshold based on camera movement
        # If many tracks have high velocity, increase threshold
        avg_velocity = 0
        if self.velocity_history:
            velocities = [np.sqrt(v[0]**2 + v[1]**2) for v in self.velocity_history.values()]
            if velocities:
                avg_velocity = np.mean(velocities)
        
        # Increase max_distance if camera is moving (high average velocity)
        adaptive_max_distance = max_distance
        if avg_velocity > 100:  # Camera moving fast
            adaptive_max_distance = int(max_distance * 2.5)  # Increase significantly
        elif avg_velocity > 50:  # Camera is moving
            adaptive_max_distance = int(max_distance * 1.8)  # Increase moderately
        
        # Greedy matching with adaptive distance threshold
        used_tracks = set()
        used_dets = set()
        matches = []
        
        # Sort by distance and match greedily
        while True:
            if distances.size == 0:
                break
            
            min_val = np.min(distances)
            if min_val > adaptive_max_distance:
                break
            
            min_idx = np.unravel_index(np.argmin(distances), distances.shape)
            track_idx, det_idx = min_idx
            
            if track_idx in used_tracks or det_idx in used_dets:
                distances[min_idx] = float('inf')
                continue
            
            matches.append((track_idx, det_idx))
            used_tracks.add(track_idx)
            used_dets.add(det_idx)
            distances[min_idx] = float('inf')
        
        # Apply matches
        for track_idx, det_idx in matches:
            track_id = track_ids[track_idx]
            det = detections[det_idx]
            
            # Calculate velocity (movement since last frame)
            old_centroid = self.tracks[track_id]['smoothed_centroid']
            new_centroid = det['center']
            
            # Update velocity (exponential moving average)
            old_velocity = self.velocity_history.get(track_id, (0, 0))
            new_velocity = (
                new_centroid[0] - old_centroid[0],
                new_centroid[1] - old_centroid[1]
            )
            # Smooth velocity to handle noise
            velocity_alpha = 0.5
            smoothed_velocity = (
                velocity_alpha * new_velocity[0] + (1 - velocity_alpha) * old_velocity[0],
                velocity_alpha * new_velocity[1] + (1 - velocity_alpha) * old_velocity[1]
            )
            self.velocity_history[track_id] = smoothed_velocity
            
            # Smooth centroid update (exponential moving average)
            alpha = 0.3  # Smoothing factor
            smoothed = (
                int(alpha * new_centroid[0] + (1 - alpha) * old_centroid[0]),
                int(alpha * new_centroid[1] + (1 - alpha) * old_centroid[1])
            )
            
            self.tracks[track_id]['centroid'] = new_centroid
            self.tracks[track_id]['smoothed_centroid'] = smoothed
            self.tracks[track_id]['disappeared'] = 0
            self.tracks[track_id]['age'] += 1
            self.tracks[track_id]['detections'] += 1
            
            det['track_id'] = track_id
            det['track_age'] = self.tracks[track_id]['age']
            det['smoothed_center'] = smoothed
        
        # Create new tracks for unmatched detections
        for i, det in enumerate(detections):
            if i not in used_dets:
                self.tracks[self.next_id] = {
                    'centroid': det['center'],
                    'smoothed_centroid': det['center'],
                    'disappeared': 0,
                    'age': 1,
                    'detections': 1
                }
                self.velocity_history[self.next_id] = (0, 0)  # Initialize velocity
                det['track_id'] = self.next_id
                det['track_age'] = 1
                self.next_id += 1
        
        return detections
    
    def detect(self, frame: np.ndarray) -> tuple:
        """
        Main detection pipeline combining all methods.
        Returns (detections, debug_info)
        """
        h, w = frame.shape[:2]
        
        # Step 1: Color detection
        color_mask = self.detect_by_color(frame)
        
        # Step 2: Motion detection
        motion_mask = self.detect_motion(frame)
        
        # Step 3: Texture analysis (optional refinement)
        refined_mask = self.analyze_texture(frame, color_mask)
        
        # Step 4: Combine color + slight motion preference
        # Use color as primary, motion as validation
        combined_mask = color_mask.copy()
        
        # Step 5: Update static detection
        self.update_static_detection(color_mask)
        static_filter = self.get_static_filter()
        
        # Step 6: Find potential sheep
        min_area = max(30, int(h * w * 0.000015))
        max_area = int(h * w * 0.008)
        detections = self.find_sheep(combined_mask, (h, w), min_area, max_area)
        
        # Step 7: Apply motion filter
        detections = self.apply_motion_filter(detections, motion_mask)
        
        # Step 8: Apply static filter (remove persistent false positives)
        detections = self.apply_static_filter(detections, static_filter)
        
        # Step 9: Track for consistent IDs
        # Use larger max_distance for drone movement (sheep can move more when camera moves)
        detections = self.track_detections(detections, max_distance=200)
        
        # Step 10: Filter by track age (require at least 2 frames to confirm)
        confirmed_detections = []
        for det in detections:
            track_id = det.get('track_id')
            if track_id and track_id in self.tracks:
                # New detections need confirmation, established tracks are kept
                if self.tracks[track_id]['age'] >= 2 or det['confidence'] > 0.6:
                    confirmed_detections.append(det)
            elif det['confidence'] > 0.55:  # High confidence new detection
                confirmed_detections.append(det)
        
        # Debug info
        debug_info = {
            'color_mask': color_mask,
            'motion_mask': motion_mask,
            'static_mask': static_filter,
            'combined_mask': combined_mask
        }
        
        return confirmed_detections, debug_info


def detect_sheep_advanced(
    video_path: str,
    output_path: str = None,
    show_preview: bool = True,
    save_output: bool = True,
    show_debug: bool = False
):
    """
    Advanced sheep detection with motion analysis and false positive filtering.
    """
    
    if not os.path.exists(video_path):
        print(f"❌ Error: Video not found at {video_path}")
        return
    
    print("🐑 Advanced Aerial Sheep Detection")
    print("=" * 60)
    print("🎯 Features:")
    print("   • Color segmentation (white/light objects)")
    print("   • Motion detection (moving objects prioritized)")
    print("   • Static false positive filtering")
    print("   • Temporal consistency (multi-frame tracking)")
    print("   • Shape analysis (sheep-like shapes)")
    print(f"📹 Input: {video_path}")
    
    # Initialize
    detector = AdvancedSheepDetector()
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Error: Could not open video")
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
            output_path = "output_advanced_sheep.mp4"
        
        out_width = frame_width * 2 if show_debug else frame_width
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (out_width, frame_height))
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
    
    # Skip first few frames for initialization
    warmup_frames = 5
    
    print(f"\n🚀 Starting detection (warming up for {warmup_frames} frames)...")
    print("Press 'q' to quit\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Detect
        detections, debug_info = detector.detect(frame)
        
        # Skip warmup (motion detector needs initialization)
        if frame_count <= warmup_frames:
            if show_preview:
                cv2.putText(frame, f"Initializing... {frame_count}/{warmup_frames}", 
                           (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.imshow('Advanced Sheep Detection', frame)
                cv2.waitKey(1)
            continue
        
        sheep_count = len(detections)
        total_detections += sheep_count
        max_sheep = max(max_sheep, sheep_count)
        
        for det in detections:
            if 'track_id' in det:
                all_track_ids.add(det['track_id'])
        
        # Draw detections
        for det in detections:
            x1, y1, x2, y2 = map(int, det['bbox'])
            track_id = det.get('track_id', 0)
            confidence = det['confidence']
            has_motion = det.get('has_motion', False)
            
            color = COLORS[track_id % len(COLORS)]
            
            # Thicker box for moving sheep
            thickness = 3 if has_motion else 2
            
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw center (use smoothed if available)
            center = det.get('smoothed_center', det['center'])
            cv2.circle(frame, center, 5, color, -1)
            cv2.circle(frame, center, 7, (255, 255, 255), 2)
            
            # Label with motion indicator
            motion_indicator = "●" if has_motion else "○"
            label = f"#{track_id} {motion_indicator}"
            
            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 4), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # Info overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (380, 150), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        info = [
            f"Frame: {frame_count}/{total_frames}",
            f"Sheep detected: {sheep_count}",
            f"Max in frame: {max_sheep}",
            f"Unique tracked: {len(all_track_ids)}",
            f"Active tracks: {len(detector.tracks)}"
        ]
        
        y = 35
        for line in info:
            cv2.putText(frame, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.55, (0, 255, 255), 2)
            y += 25
        
        # Legend
        cv2.putText(frame, "● = moving  ○ = stationary", (20, y + 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        
        # Debug view
        if show_debug:
            # Create debug panel
            color_mask = debug_info['color_mask']
            motion_mask = debug_info['motion_mask']
            
            # Stack masks vertically
            debug_h = frame_height // 2
            color_small = cv2.resize(color_mask, (frame_width, debug_h))
            motion_small = cv2.resize(motion_mask, (frame_width, debug_h))
            
            # Colorize
            color_vis = cv2.cvtColor(color_small, cv2.COLOR_GRAY2BGR)
            color_vis[:, :, 0] = 0  # Remove blue
            color_vis[:, :, 2] = 0  # Remove red - green only
            
            motion_vis = cv2.cvtColor(motion_small, cv2.COLOR_GRAY2BGR)
            motion_vis[:, :, 0] = 0  # Remove blue
            motion_vis[:, :, 1] = 0  # Remove green - red only
            
            # Labels
            cv2.putText(color_vis, "COLOR DETECTION", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(motion_vis, "MOTION DETECTION", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            debug_panel = np.vstack([color_vis, motion_vis])
            output_frame = np.hstack([frame, debug_panel])
        else:
            output_frame = frame
        
        # Progress
        if frame_count % 30 == 0:
            pct = (frame_count / total_frames) * 100
            print(f"   {pct:.1f}% | Frame {frame_count} | Sheep: {sheep_count} | Tracks: {len(all_track_ids)}")
        
        # Save
        if video_writer:
            video_writer.write(output_frame)
        
        # Preview
        if show_preview:
            display = output_frame
            max_w = 1400 if show_debug else 1280
            if display.shape[1] > max_w:
                scale = max_w / display.shape[1]
                display = cv2.resize(display, None, fx=scale, fy=scale)
            
            cv2.imshow('Advanced Sheep Detection - Press Q to quit', display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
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
    VIDEO_PATH = "videos/farm_drone2.mp4"
    
    detect_sheep_advanced(
        video_path=VIDEO_PATH,
        output_path="output_advanced_sheep.mp4",
        show_preview=True,
        save_output=True,
        show_debug=False# Shows color + motion detection panels
    )
