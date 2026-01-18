"""
Herd Logic Module
=================
Logic to analyze sheep detections and generate navigation commands.
Converts detection data into actionable commands for robot movement.
"""

import numpy as np
from typing import Dict, List, Optional


def compute_herd_metrics(detections: List[Dict], frame_width: int, frame_height: int) -> Optional[Dict]:
    """
    Compute herd metrics from sheep detections.
    
    Calculates the center of mass, count, and spread of detected sheep
    to understand herd position and distribution.
    
    Args:
        detections: List of detection dictionaries with 'x', 'y', 'width', 'height'
        frame_width: Width of the frame in pixels
        frame_height: Height of the frame in pixels
    
    Returns:
        Dictionary with keys: 'cx', 'cy', 'count', 'spread_x', 'spread_y'
        Returns None if detections is empty
    
    Example:
        >>> detections = [{"x": 412.1, "y": 357.7, "width": 94.5, "height": 46.7}]
        >>> metrics = compute_herd_metrics(detections, 1920, 1080)
        >>> metrics["cx"]
        412.1
    """
    if not detections or len(detections) == 0:
        return None
    
    # Extract x and y positions (center coordinates)
    x_positions = [det["x"] for det in detections if "x" in det]
    y_positions = [det["y"] for det in detections if "y" in det]
    
    if not x_positions or not y_positions:
        return None
    
    # Convert to numpy arrays for calculations
    x_array = np.array(x_positions)
    y_array = np.array(y_positions)
    
    # Compute center of mass (average positions)
    cx = float(np.mean(x_array))
    cy = float(np.mean(y_array))
    
    # Count
    count = len(detections)
    
    # Compute spread (standard deviation normalized by frame dimensions)
    spread_x = float(np.std(x_array)) / frame_width if frame_width > 0 else 0.0
    spread_y = float(np.std(y_array)) / frame_height if frame_height > 0 else 0.0
    
    return {
        "cx": cx,
        "cy": cy,
        "count": count,
        "spread_x": spread_x,
        "spread_y": spread_y
    }


def decide_command(herd: Optional[Dict], frame_width: int, frame_height: int) -> str:
    """
    Decide navigation command based on herd position.
    
    Uses threshold-based rules to determine which direction the robot
    should move to approach or maintain position relative to the herd.
    
    Args:
        herd: Herd metrics dictionary from compute_herd_metrics(), or None
        frame_width: Width of the frame in pixels
        frame_height: Height of the frame in pixels
    
    Returns:
        Command string: "MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", 
        "MOVE_BACK", "HOLD_POSITION", or "STOP_NO_SHEEP"
    
    Example:
        >>> herd = {"cx": 200, "cy": 500, "count": 5}
        >>> command = decide_command(herd, 1920, 1080)
        >>> command
        'MOVE_LEFT'
    """
    # No herd detected
    if herd is None:
        return "STOP_NO_SHEEP"
    
    # Get herd center position
    cx = herd["cx"]
    cy = herd["cy"]
    
    # Define thresholds
    left_threshold = 0.4 * frame_width
    right_threshold = 0.6 * frame_width
    forward_threshold = 0.4 * frame_height
    back_threshold = 0.7 * frame_height
    
    # Decision logic: prioritize left/right, then forward/back
    if cx < left_threshold:
        return "MOVE_LEFT"
    elif cx > right_threshold:
        return "MOVE_RIGHT"
    elif cy < forward_threshold:
        return "MOVE_FORWARD"
    elif cy > back_threshold:
        return "MOVE_BACK"
    else:
        return "HOLD_POSITION"


if __name__ == "__main__":
    """
    Test the herd logic functions with sample detections.
    """
    print("🐑 Herd Logic Test")
    print("=" * 60)
    
    # Test case 1: Empty detections
    print("\n1️⃣ Test: Empty detections")
    metrics = compute_herd_metrics([], 1920, 1080)
    command = decide_command(metrics, 1920, 1080)
    print(f"   Metrics: {metrics}")
    print(f"   Command: {command}")
    assert metrics is None, "Should return None for empty detections"
    assert command == "STOP_NO_SHEEP", "Should return STOP_NO_SHEEP"
    print("   ✅ Passed")
    
    # Test case 2: Single detection (left side)
    print("\n2️⃣ Test: Single detection (left side)")
    detections = [
        {"x": 200.0, "y": 500.0, "width": 94.5, "height": 46.7, "confidence": 0.9, "class": "sheep"}
    ]
    metrics = compute_herd_metrics(detections, 1920, 1080)
    command = decide_command(metrics, 1920, 1080)
    print(f"   Detection: {detections[0]}")
    print(f"   Metrics: {metrics}")
    print(f"   Command: {command}")
    assert metrics is not None, "Should return metrics"
    assert metrics["count"] == 1, "Should count 1 sheep"
    assert command == "MOVE_LEFT", "Should move left (cx=200 < 0.4*1920=768)"
    print("   ✅ Passed")
    
    # Test case 3: Multiple detections (right side)
    print("\n3️⃣ Test: Multiple detections (right side)")
    detections = [
        {"x": 1500.0, "y": 400.0, "width": 94.5, "height": 46.7, "confidence": 0.9, "class": "sheep"},
        {"x": 1600.0, "y": 450.0, "width": 94.5, "height": 46.7, "confidence": 0.85, "class": "sheep"},
        {"x": 1550.0, "y": 500.0, "width": 94.5, "height": 46.7, "confidence": 0.88, "class": "sheep"}
    ]
    metrics = compute_herd_metrics(detections, 1920, 1080)
    command = decide_command(metrics, 1920, 1080)
    print(f"   Detections: {len(detections)} sheep")
    print(f"   Metrics: cx={metrics['cx']:.1f}, cy={metrics['cy']:.1f}, count={metrics['count']}")
    print(f"   Spread: x={metrics['spread_x']:.3f}, y={metrics['spread_y']:.3f}")
    print(f"   Command: {command}")
    assert metrics["count"] == 3, "Should count 3 sheep"
    assert command == "MOVE_RIGHT", "Should move right (cx > 0.6*1920=1152)"
    print("   ✅ Passed")
    
    # Test case 4: Center position (hold)
    print("\n4️⃣ Test: Center position (hold)")
    detections = [
        {"x": 960.0, "y": 600.0, "width": 94.5, "height": 46.7, "confidence": 0.9, "class": "sheep"}
    ]
    metrics = compute_herd_metrics(detections, 1920, 1080)
    command = decide_command(metrics, 1920, 1080)
    print(f"   Detection: cx=960, cy=600")
    print(f"   Metrics: {metrics}")
    print(f"   Command: {command}")
    assert command == "HOLD_POSITION", "Should hold position (center area)"
    print("   ✅ Passed")
    
    # Test case 5: Forward (top of frame)
    print("\n5️⃣ Test: Forward (top of frame)")
    detections = [
        {"x": 960.0, "y": 200.0, "width": 94.5, "height": 46.7, "confidence": 0.9, "class": "sheep"}
    ]
    metrics = compute_herd_metrics(detections, 1920, 1080)
    command = decide_command(metrics, 1920, 1080)
    print(f"   Detection: cx=960, cy=200")
    print(f"   Command: {command}")
    assert command == "MOVE_FORWARD", "Should move forward (cy < 0.4*1080=432)"
    print("   ✅ Passed")
    
    # Test case 6: Back (bottom of frame)
    print("\n6️⃣ Test: Back (bottom of frame)")
    detections = [
        {"x": 960.0, "y": 900.0, "width": 94.5, "height": 46.7, "confidence": 0.9, "class": "sheep"}
    ]
    metrics = compute_herd_metrics(detections, 1920, 1080)
    command = decide_command(metrics, 1920, 1080)
    print(f"   Detection: cx=960, cy=900")
    print(f"   Command: {command}")
    assert command == "MOVE_BACK", "Should move back (cy > 0.7*1080=756)"
    print("   ✅ Passed")
    
    # Test case 7: Multiple sheep with spread
    print("\n7️⃣ Test: Multiple sheep with spread")
    detections = [
        {"x": 412.1, "y": 357.7, "width": 94.5, "height": 46.7, "confidence": 0.9, "class": "sheep"},
        {"x": 500.0, "y": 400.0, "width": 94.5, "height": 46.7, "confidence": 0.85, "class": "sheep"},
        {"x": 450.0, "y": 380.0, "width": 94.5, "height": 46.7, "confidence": 0.88, "class": "sheep"},
        {"x": 480.0, "y": 390.0, "width": 94.5, "height": 46.7, "confidence": 0.87, "class": "sheep"},
        {"x": 460.0, "y": 375.0, "width": 94.5, "height": 46.7, "confidence": 0.86, "class": "sheep"}
    ]
    metrics = compute_herd_metrics(detections, 1920, 1080)
    command = decide_command(metrics, 1920, 1080)
    print(f"   Detections: {len(detections)} sheep")
    print(f"   Center: ({metrics['cx']:.1f}, {metrics['cy']:.1f})")
    print(f"   Spread: x={metrics['spread_x']:.4f}, y={metrics['spread_y']:.4f}")
    print(f"   Command: {command}")
    assert metrics["count"] == 5, "Should count 5 sheep"
    print("   ✅ Passed")
    
    print("\n" + "=" * 60)
    print("✅ All tests passed!")
