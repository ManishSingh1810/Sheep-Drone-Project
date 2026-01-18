"""
Process Video with Local SAM3 Detection
=======================================
Processes drone video using local SAM3 instead of Roboflow API.
"""

import cv2
import os
import sys
import argparse
import tempfile
from pathlib import Path
from typing import Optional, List, Dict

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.sam3_local import LocalSAM3Detector
from src.herd_logic import compute_herd_metrics, decide_command
import sys
import os

# Add main.py to path for OpenCV detector
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from main import AdvancedSheepDetector
    OPENCV_DETECTOR_AVAILABLE = True
except ImportError as e:
    OPENCV_DETECTOR_AVAILABLE = False
    AdvancedSheepDetector = None

# Try to import official Meta SAM3
try:
    from src.sam3_meta import MetaSAM3Detector
    META_SAM3_AVAILABLE = True
except ImportError:
    META_SAM3_AVAILABLE = False
    MetaSAM3Detector = None


def process_video_local_sam3(
    input_path: str,
    output_path: str,
    model_path: str = "models/sam3.pt",
    process_interval: int = 5,
    temp_frame_path: Optional[str] = None,
    show_live: bool = True
):
    """
    Process video to detect sheep using local SAM3 and generate navigation commands.
    
    Args:
        input_path: Path to input video file
        output_path: Path to output video file
        model_path: Path to sam3.pt model file
        process_interval: Process every Nth frame (1 = every frame)
        temp_frame_path: Path for temporary frame file (None = auto-generate)
    """
    # Validate input file
    if not os.path.exists(input_path):
        print(f"❌ Error: Input video not found: {input_path}")
        return
    
    # Note: If model_path is "sam3.pt", Ultralytics will auto-download it
    # Only check if it's a custom path
    if model_path != "sam3.pt" and not os.path.exists(model_path):
        print(f"❌ Error: SAM3 model not found: {model_path}")
        print(f"   Use 'sam3.pt' for auto-download, or provide a valid path")
        return
    
    # Create output directory if needed
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"📁 Created output directory: {output_dir}")
    
    # Setup temporary frame file
    if temp_frame_path is None:
        temp_dir = tempfile.gettempdir()
        temp_frame_path = os.path.join(temp_dir, "temp_frame_sam3_detection.jpg")
    
    print("🐑 Sheep Detection Video Processing (Local SAM3)")
    print("=" * 60)
    print(f"📹 Input: {input_path}")
    print(f"💾 Output: {output_path}")
    print(f"🤖 Model: {model_path}")
    print(f"⚡ Processing: Every {process_interval} frame(s)")
    print(f"📸 Temp frame: {temp_frame_path}")
    print(f"👁️  Live preview: {'ON' if show_live else 'OFF'}")
    print()
    
    # Initialize detector - prioritize: Meta SAM3 > OpenCV > Local SAM
    detector = None
    detector_type = "unknown"
    
    # Check for official Meta SAM3 first (best accuracy)
    use_meta_sam3 = os.environ.get("USE_META_SAM3", "false").lower() == "true"
    if use_meta_sam3 and META_SAM3_AVAILABLE and MetaSAM3Detector is not None:
        try:
            print("🔧 Initializing official Meta SAM3 detector...")
            print("   (Best accuracy - requires HuggingFace authentication)")
            detector = MetaSAM3Detector()
            detector_type = "meta_sam3"
            print("✅ Official Meta SAM3 detector ready!")
            print()
        except Exception as e:
            print(f"⚠️  Meta SAM3 initialization failed: {e}")
            print("   Falling back to OpenCV detector...")
            use_meta_sam3 = False
    
    # Fall back to OpenCV detector (fast and accurate)
    if not use_meta_sam3 and OPENCV_DETECTOR_AVAILABLE and AdvancedSheepDetector is not None:
        print("🔧 Initializing fast OpenCV detector...")
        print("   (Using OpenCV for real-time detection - much faster than SAM)")
        detector = AdvancedSheepDetector()
        detector_type = "opencv"
        print("✅ OpenCV detector ready! (Fast and accurate)")
        print()
    elif not use_meta_sam3:
        # Fall back to local SAM (slow)
        print("⚠️  OpenCV detector not available, falling back to local SAM...")
        try:
            print("🔧 Initializing local SAM detector...")
            detector = LocalSAM3Detector(model_path=model_path)
            detector_type = "local_sam"
            print("✅ Local SAM detector ready!")
            print("   ⚠️  Note: SAM is very slow on CPU (~60s per frame)")
            print()
        except Exception as e:
            print(f"❌ Error initializing detector: {e}")
            return
    
    # Open video
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"❌ Error: Could not open video: {input_path}")
        return
    
    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📊 Video: {frame_width}x{frame_height} @ {fps}fps, {total_frames} frames")
    print()
    
    # Setup output video writer
    codec_options = [
        ('avc1', 'H.264/AVC'),
        ('H264', 'H.264'),
        ('mp4v', 'MPEG-4'),
    ]
    
    out = None
    used_codec = None
    
    for codec_str, codec_name in codec_options:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec_str)
            test_writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
            if test_writer.isOpened():
                out = test_writer
                used_codec = codec_name
                print(f"✅ Using codec: {codec_name} ({codec_str})")
                break
            else:
                test_writer.release()
        except Exception as e:
            continue
    
    if out is None or not out.isOpened():
        print(f"❌ Error: Could not create output video with any codec: {output_path}")
        cap.release()
        return
    
    # Processing variables
    frame_count = 0
    processed_count = 0
    current_detections: List[Dict] = []
    current_herd_metrics: Optional[Dict] = None
    current_command = "STOP_NO_SHEEP"
    
    # Track total unique sheep detected using track IDs
    unique_sheep_track_ids = set()  # Track unique sheep by their track_id
    max_sheep_in_frame = 0
    total_sheep_detected = 0  # Initialize to avoid UnboundLocalError
    
    print("🚀 Processing video...")
    print()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process frame if it's the Nth frame
            if frame_count % process_interval == 0:
                try:
                    # Use appropriate detector based on type
                    if detector_type == "meta_sam3":
                        # Official Meta SAM3 detection
                        cv2.imwrite(temp_frame_path, frame)
                        detections = detector.detect_sheep(temp_frame_path)
                    elif detector_type == "opencv" and OPENCV_DETECTOR_AVAILABLE and AdvancedSheepDetector is not None and isinstance(detector, AdvancedSheepDetector):
                        # Fast OpenCV detection (already has tracking built-in)
                        detections_raw, _ = detector.detect(frame)
                        
                        # Convert to standard format and track unique sheep
                        detections = []
                        for det in detections_raw:
                            x1, y1, x2, y2 = det['bbox']
                            center_x, center_y = det['center']
                            width = x2 - x1
                            height = y2 - y1
                            
                            # Get track_id if available (for unique counting)
                            track_id = det.get('track_id')
                            if track_id is not None:
                                unique_sheep_track_ids.add(track_id)
                            
                            detections.append({
                                "x": float(center_x),
                                "y": float(center_y),
                                "width": float(width),
                                "height": float(height),
                                "confidence": float(det.get('confidence', 0.8)),
                                "class": "sheep",
                                "track_id": track_id  # Preserve track_id for display
                            })
                    else:
                        # SAM detection (slower)
                        cv2.imwrite(temp_frame_path, frame)
                        detections = detector.detect_sheep(temp_frame_path)
                    
                    if detections:
                        # Update counts
                        num_sheep_this_frame = len(detections)
                        max_sheep_in_frame = max(max_sheep_in_frame, num_sheep_this_frame)
                        
                        # For SAM detections (no built-in tracking), use position-based deduplication
                        if not isinstance(detector, AdvancedSheepDetector):
                            # Simple position-based tracking for SAM (less accurate)
                            for det in detections:
                                # Use a grid-based approach to avoid counting same sheep
                                pos_key = (int(det["x"] / 100), int(det["y"] / 100))
                                unique_sheep_track_ids.add(pos_key)
                        
                        # Update total unique sheep count
                        total_sheep_detected = len(unique_sheep_track_ids)
                        
                        # Compute herd metrics
                        herd_metrics = compute_herd_metrics(
                            detections, frame_width, frame_height
                        )
                        
                        # Decide command
                        command = decide_command(herd_metrics, frame_width, frame_height)
                        
                        # Update current state
                        current_detections = detections
                        current_herd_metrics = herd_metrics
                        current_command = command
                        
                        processed_count += 1
                        
                        if processed_count % 5 == 0 or processed_count == 1:
                            print(f"   ✅ Frame {frame_count}/{total_frames} | "
                                  f"Sheep: {num_sheep_this_frame} | Total: {total_sheep_detected} | Command: {current_command}")
                    else:
                        # No detections - update total count anyway (in case tracks persist)
                        total_sheep_detected = len(unique_sheep_track_ids)
                        current_detections = []
                        current_herd_metrics = None
                        current_command = "STOP_NO_SHEEP"
                
                except Exception as e:
                    print(f"⚠️  Error processing frame {frame_count}: {e}")
                    import traceback
                    traceback.print_exc()
                    # Keep previous detections/command on error
                    continue
            
            # Draw annotations on frame (for all frames, not just processed ones)
            annotated_frame = frame.copy()
            
            # Draw sheep bounding boxes
            for det in current_detections:
                x = det["x"]
                y = det["y"]
                width = det["width"]
                height = det["height"]
                
                # Convert center coordinates to corner coordinates
                x1 = int(x - width / 2)
                y1 = int(y - height / 2)
                x2 = int(x + width / 2)
                y2 = int(y + height / 2)
                
                # Clamp to frame bounds
                x1 = max(0, min(x1, frame_width))
                y1 = max(0, min(y1, frame_height))
                x2 = max(0, min(x2, frame_width))
                y2 = max(0, min(y2, frame_height))
                
                # Draw green rectangle
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw track ID if available
                track_id = det.get("track_id")
                if track_id is not None:
                    label = f"#{track_id}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(annotated_frame, (x1, y1 - th - 4), (x1 + tw + 4, y1), (0, 255, 0), -1)
                    cv2.putText(annotated_frame, label, (x1 + 2, y1 - 2), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            
            # Draw herd centroid (red circle)
            if current_herd_metrics:
                cx = int(current_herd_metrics["cx"])
                cy = int(current_herd_metrics["cy"])
                
                # Clamp to frame bounds
                cx = max(0, min(cx, frame_width))
                cy = max(0, min(cy, frame_height))
                
                # Draw red circle
                cv2.circle(annotated_frame, (cx, cy), 10, (0, 0, 255), -1)
                cv2.circle(annotated_frame, (cx, cy), 15, (0, 0, 255), 2)
            
            # Draw text overlay
            text_lines = [
                f"Frame: {frame_count}/{total_frames}",
                f"Sheep in frame: {len(current_detections)}",
                f"Total sheep detected: {total_sheep_detected}",
                f"Max in frame: {max_sheep_in_frame}",
                f"Command: {current_command}",
                f"Method: {'Meta SAM3' if detector_type == 'meta_sam3' else 'OpenCV (Fast)' if detector_type == 'opencv' else 'Local SAM'}"
            ]
            
            # Background for text (semi-transparent)
            text_y_start = 10
            text_height = 30
            for i, line in enumerate(text_lines):
                y_pos = text_y_start + (i * text_height)
                # Get text size for background
                (text_width, text_height_actual), _ = cv2.getTextSize(
                    line, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
                )
                # Draw background rectangle
                cv2.rectangle(
                    annotated_frame,
                    (5, y_pos - text_height_actual - 5),
                    (text_width + 15, y_pos + 5),
                    (0, 0, 0),
                    -1
                )
                # Draw text
                cv2.putText(
                    annotated_frame,
                    line,
                    (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )
            
            # Write frame to output video
            out.write(annotated_frame)
            
            # Show live preview
            if show_live:
                # Resize for display if too large
                display_frame = annotated_frame.copy()
                max_display_width = 1280
                max_display_height = 720
                
                h, w = display_frame.shape[:2]
                if w > max_display_width or h > max_display_height:
                    scale = min(max_display_width / w, max_display_height / h)
                    new_w = int(w * scale)
                    new_h = int(h * scale)
                    display_frame = cv2.resize(display_frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                
                cv2.imshow("🐑 Live Sheep Detection (Press 'q' to quit)", display_frame)
                
                # Check for quit key
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n⚠️  Processing stopped by user (pressed 'q')")
                    break
        
        print()
        print("=" * 60)
        print("✅ Processing Complete!")
        print(f"📊 Total frames: {frame_count}")
        print(f"🔍 Frames processed: {processed_count}")
        print(f"🐑 Total unique sheep detected: {total_sheep_detected}")
        print(f"🐑 Max sheep in single frame: {max_sheep_in_frame}")
        print(f"💾 Output saved to: {output_path}")
        if show_live:
            print("👁️  Live preview was shown")
        print("=" * 60)
    
    finally:
        # Cleanup
        cap.release()
        
        if out is not None:
            out.release()
            import time
            time.sleep(0.5)
        
        # Close preview window
        cv2.destroyAllWindows()
        
        # Remove temporary frame file
        if os.path.exists(temp_frame_path):
            try:
                os.remove(temp_frame_path)
            except:
                pass
        
        # Verify output file
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            if file_size > 0:
                print(f"✅ Output video file created: {file_size / (1024*1024):.1f} MB")
            else:
                print(f"⚠️  Warning: Output file exists but is empty")


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Process drone video with local SAM3 detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.process_video_local_sam3 --input videos/farm_drone.mp4 --output output/farm_drone_sam3.mp4
  python -m src.process_video_local_sam3 -i videos/farm_drone.mp4 -o output/result.mp4 --model models/sam3.pt --interval 10
        """
    )
    
    parser.add_argument(
        "--input", "-i",
        type=str,
        default="videos/farm_drone.mp4",
        help="Input video file path (default: videos/farm_drone.mp4)"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="output/farm_drone_sam3_commands.mp4",
        help="Output video file path (default: output/farm_drone_sam3_commands.mp4)"
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="sam3.pt",
        help="SAM3 model name or path (default: sam3.pt - auto-downloads via Ultralytics)"
    )
    
    parser.add_argument(
        "--interval",
        type=int,
        default=5,
        help="Process every Nth frame (default: 5)"
    )
    
    parser.add_argument(
        "--live", "--show-live",
        action="store_true",
        default=True,
        help="Show live preview window (default: True)"
    )
    
    parser.add_argument(
        "--no-live",
        action="store_false",
        dest="live",
        help="Disable live preview (process silently)"
    )
    
    args = parser.parse_args()
    
    # Run processing
    process_video_local_sam3(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        process_interval=args.interval,
        show_live=args.live
    )


if __name__ == "__main__":
    main()

