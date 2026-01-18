"""
Process Video with Sheep Detection and Command Generation
=========================================================
Main script to process drone video, detect sheep, and generate navigation commands.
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

from src.rf_client import run_sheep_workflow_on_image, extract_sheep_detections
from src.herd_logic import compute_herd_metrics, decide_command


def process_video(
    input_path: str,
    output_path: str,
    process_interval: int = 5,
    temp_frame_path: Optional[str] = None
):
    """
    Process video to detect sheep and generate navigation commands.
    
    Args:
        input_path: Path to input video file
        output_path: Path to output video file
        process_interval: Process every Nth frame (1 = every frame)
        temp_frame_path: Path for temporary frame file (None = auto-generate)
    """
    # Validate input file
    if not os.path.exists(input_path):
        print(f"❌ Error: Input video not found: {input_path}")
        return
    
    # Create output directory if needed
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"📁 Created output directory: {output_dir}")
    
    # Setup temporary frame file
    if temp_frame_path is None:
        # Use system temp directory
        temp_dir = tempfile.gettempdir()
        temp_frame_path = os.path.join(temp_dir, "temp_frame_sheep_detection.jpg")
    
    print("🐑 Sheep Detection Video Processing")
    print("=" * 60)
    print(f"📹 Input: {input_path}")
    print(f"💾 Output: {output_path}")
    print(f"⚡ Processing: Every {process_interval} frame(s)")
    print(f"📸 Temp frame: {temp_frame_path}")
    print()
    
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
    # Try multiple codecs for compatibility
    codecs_to_try = [
        ('avc1', 'H.264/AVC'),
        ('mp4v', 'MPEG-4'),
        ('XVID', 'XVID'),
    ]
    
    out = None
    used_codec = None
    
    for codec_str, codec_name in codecs_to_try:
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
    
    print("🚀 Processing video...")
    print("Press 'q' to quit (if preview window is open)")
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
                    # Save current frame temporarily
                    cv2.imwrite(temp_frame_path, frame)
                    
                    # Run Roboflow workflow
                    result = run_sheep_workflow_on_image(temp_frame_path)
                    
                    # Extract sheep detections
                    detections = extract_sheep_detections(result)
                    
                    if detections:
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
                        
                        if processed_count % 10 == 0:
                            print(f"   Processed frame {frame_count}/{total_frames} "
                                  f"({processed_count} API calls) - {len(detections)} sheep, "
                                  f"command: {current_command}")
                    else:
                        # No detections
                        current_detections = []
                        current_herd_metrics = None
                        current_command = "STOP_NO_SHEEP"
                
                except Exception as e:
                    print(f"⚠️  Error processing frame {frame_count}: {e}")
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
                f"Sheep: {len(current_detections)}",
                f"Command: {current_command}"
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
        
        print()
        print("=" * 60)
        print("✅ Processing Complete!")
        print(f"📊 Total frames: {frame_count}")
        print(f"🔍 Frames processed via API: {processed_count}")
        print(f"💾 Output saved to: {output_path}")
        print("=" * 60)
    
    finally:
        # Cleanup - ensure video is properly finalized
        cap.release()
        
        if out is not None:
            # Ensure all frames are written
            out.release()
            # Small delay to ensure file is flushed
            import time
            time.sleep(0.5)
        
        # Remove temporary frame file
        if os.path.exists(temp_frame_path):
            try:
                os.remove(temp_frame_path)
            except:
                pass  # Ignore cleanup errors
        
        # Verify output file exists and has content
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            if file_size > 0:
                print(f"✅ Output video file created: {file_size / (1024*1024):.1f} MB")
            else:
                print(f"⚠️  Warning: Output file exists but is empty")


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Process drone video to detect sheep and generate navigation commands",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.process_video --input videos/farm_drone.mp4 --output output/farm_drone_sheep_commands.mp4
  python -m src.process_video -i videos/farm_drone.mp4 -o output/result.mp4 --interval 10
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
        default="output/farm_drone_sheep_commands.mp4",
        help="Output video file path (default: output/farm_drone_sheep_commands.mp4)"
    )
    
    parser.add_argument(
        "--interval",
        type=int,
        default=5,
        help="Process every Nth frame (default: 5)"
    )
    
    parser.add_argument(
        "--temp-frame",
        type=str,
        default=None,
        help="Temporary frame file path (default: auto-generate in temp directory)"
    )
    
    args = parser.parse_args()
    
    # Run processing
    process_video(
        input_path=args.input,
        output_path=args.output,
        process_interval=args.interval,
        temp_frame_path=args.temp_frame
    )


if __name__ == "__main__":
    main()

