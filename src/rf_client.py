"""
Roboflow Client Module
======================
Client for interacting with Roboflow workflow API.
Handles inference requests and result processing.
"""

import os
import sys
import json
from typing import Dict, Optional
from inference_sdk import InferenceHTTPClient

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    ROBOFLOW_API_URL,
    ROBOFLOW_WORKSPACE,
    ROBOFLOW_WORKFLOW_ID,
    get_roboflow_api_key
)


# Global client instance (lazy initialization)
_client: Optional[InferenceHTTPClient] = None


def get_rf_client() -> InferenceHTTPClient:
    """
    Get or create Roboflow Inference HTTP client.
    Uses singleton pattern to reuse client instance.
    
    Returns:
        InferenceHTTPClient instance configured with API settings
        
    Raises:
        ValueError: If API key is not configured
    """
    global _client
    
    if _client is None:
        api_key = get_roboflow_api_key()
        
        _client = InferenceHTTPClient(
            api_url=ROBOFLOW_API_URL,
            api_key=api_key
        )
    
    return _client


def run_sheep_workflow_on_image(image_path: str) -> Dict:
    """
    Run Roboflow sheep detection workflow on a single image.
    
    Args:
        image_path: Path to image file (JPG, PNG, etc.)
    
    Returns:
        Dictionary containing workflow results (raw JSON response)
        
    Raises:
        FileNotFoundError: If image file does not exist
        ValueError: If API key is not configured
        Exception: If workflow execution fails
    """
    # Validate image file exists
    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Image file not found: {image_path}\n"
            f"Please provide a valid path to an image file."
        )
    
    # Get client
    try:
        client = get_rf_client()
    except ValueError as e:
        raise ValueError(
            f"Failed to initialize Roboflow client: {e}\n"
            f"Make sure ROBOFLOW_API_KEY environment variable is set."
        )
    
    # Run workflow
    try:
        result = client.run_workflow(
            workspace_name=ROBOFLOW_WORKSPACE,
            workflow_id=ROBOFLOW_WORKFLOW_ID,
            images={"image": image_path},
            use_cache=True  # Cache workflow definition for 15 minutes
        )
        
        return result
    
    except Exception as e:
        raise Exception(
            f"Failed to run workflow on image '{image_path}': {e}\n"
            f"Workspace: {ROBOFLOW_WORKSPACE}\n"
            f"Workflow ID: {ROBOFLOW_WORKFLOW_ID}"
        )


def format_workflow_result(result: Dict) -> str:
    """
    Format workflow result as readable JSON string.
    
    Args:
        result: Workflow result dictionary
    
    Returns:
        Formatted JSON string
    """
    return json.dumps(result, indent=2, default=str)


def extract_sheep_detections(result: Dict) -> list[Dict]:
    """
    Extract sheep detections from Roboflow workflow result.
    
    Given a workflow result dict, return a list of simplified detections
    only for class 'sheep', each as:
    {
        "x": float,      # center x in pixels
        "y": float,      # center y in pixels
        "width": float,
        "height": float,
        "confidence": float,
        "class": str
    }
    
    If no outputs or predictions, return an empty list.
    
    Args:
        result: Workflow result dictionary from run_sheep_workflow_on_image()
    
    Returns:
        List of simplified sheep detection dictionaries
    """
    sheep_detections = []
    
    # Safely navigate the result structure
    try:
        predictions = []
        
        # Handle new format: result["outputs"][0]["predictions"]["predictions"]
        if isinstance(result, dict) and "outputs" in result:
            outputs = result.get("outputs", [])
            if outputs and isinstance(outputs, list) and len(outputs) > 0:
                first_output = outputs[0]
                if isinstance(first_output, dict) and "predictions" in first_output:
                    predictions_data = first_output.get("predictions", {})
                    if isinstance(predictions_data, dict) and "predictions" in predictions_data:
                        predictions = predictions_data.get("predictions", [])
        
        # Handle old format: result[0]["predictions"]["predictions"] (list at top level)
        elif isinstance(result, list) and len(result) > 0:
            first_item = result[0]
            if isinstance(first_item, dict) and "predictions" in first_item:
                pred_data = first_item.get("predictions", {})
                if isinstance(pred_data, dict) and "predictions" in pred_data:
                    predictions = pred_data.get("predictions", [])
        
        # Ensure predictions is a list
        if not isinstance(predictions, list):
            return sheep_detections
        
        # Filter for sheep detections (case-insensitive)
        for pred in predictions:
            if not isinstance(pred, dict):
                continue
            
            # Check if class is "sheep" (case-insensitive)
            # If no class field, assume all detections are sheep (for workflows that only detect sheep)
            pred_class = pred.get("class", "").lower() if pred.get("class") else ""
            
            # If class is specified and it's not "sheep", skip it
            if pred_class and pred_class != "sheep":
                continue
            
            # Extract required fields
            x = pred.get("x")
            y = pred.get("y")
            width = pred.get("width")
            height = pred.get("height")
            confidence = pred.get("confidence")
            
            # Validate all required fields are present and numeric
            if all(v is not None for v in [x, y, width, height, confidence]):
                try:
                    sheep_detections.append({
                        "x": float(x),
                        "y": float(y),
                        "width": float(width),
                        "height": float(height),
                        "confidence": float(confidence),
                        "class": pred.get("class", "sheep")
                    })
                except (ValueError, TypeError):
                    # Skip invalid numeric values
                    continue
    
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        # Silently handle any structure mismatches
        pass
    
    return sheep_detections


if __name__ == "__main__":
    """
    Test the Roboflow client with a demo image.
    """
    import sys
    
    print("🐑 Roboflow Sheep Detection Workflow Test")
    print("=" * 60)
    
    # Test image path (use first available frame if test.jpg doesn't exist)
    test_image = "videos/test.jpg"
    
    # Fallback to existing frames if test.jpg doesn't exist
    if not os.path.exists(test_image):
        # Try to find any image in data/frames_raw
        import glob
        frames = glob.glob("data/frames_raw/*.jpg")
        if frames:
            test_image = sorted(frames)[0]
            print(f"⚠️  Using existing frame: {test_image}")
        else:
            print(f"❌ Test image not found: {test_image}")
            print("   Please provide a valid image path or extract frames first.")
            sys.exit(1)
    
    print(f"📸 Image: {test_image}")
    print(f"🔗 Workspace: {ROBOFLOW_WORKSPACE}")
    print(f"🆔 Workflow: {ROBOFLOW_WORKFLOW_ID}")
    print(f"\n🚀 Running workflow...\n")
    
    try:
        # Run workflow
        result = run_sheep_workflow_on_image(test_image)
        
        # Format and print result
        formatted = format_workflow_result(result)
        print("✅ Workflow completed successfully!")
        print("\n📊 Result:")
        print("-" * 60)
        print(formatted)
        print("-" * 60)
        
        # Extract and display sheep detections
        sheep_detections = extract_sheep_detections(result)
        
        print(f"\n🐑 Sheep Detections: {len(sheep_detections)} found")
        
        if sheep_detections:
            print("\n📋 Simplified Sheep Detections:")
            print("-" * 60)
            for i, det in enumerate(sheep_detections[:10], 1):  # Show first 10
                print(f"  {i}. x={det['x']:.1f}, y={det['y']:.1f}, "
                      f"w={det['width']:.1f}, h={det['height']:.1f}, "
                      f"conf={det['confidence']:.2f}")
            if len(sheep_detections) > 10:
                print(f"  ... and {len(sheep_detections) - 10} more")
            print("-" * 60)
        else:
            print("  ⚠️  No sheep detections found in result")
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"❌ Configuration Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

