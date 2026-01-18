"""
Official Meta SAM3 Detection Module
===================================
Uses the official Meta SAM3 repository for sheep detection.
Requires HuggingFace authentication to download model checkpoints.
"""

import os
import cv2
import numpy as np
from typing import List, Dict, Optional
from PIL import Image
import torch

try:
    import sam3
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    SAM3_META_AVAILABLE = True
except ImportError as e:
    SAM3_META_AVAILABLE = False
    # Don't print warning here - let it fail gracefully when actually used


class MetaSAM3Detector:
    """
    Official Meta SAM3 detector for sheep segmentation.
    Uses text prompts for detection.
    """
    
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu", 
                 confidence_threshold: float = 0.5):
        """
        Initialize Meta SAM3 detector.
        
        Args:
            device: Device to run on ('cuda' or 'cpu')
            confidence_threshold: Confidence threshold for detections
        """
        if not SAM3_META_AVAILABLE:
            raise ImportError(
                "Official SAM3 not available. Please install: pip install -e sam3_repo/"
            )
        
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.processor = None
        self.current_inference_state = None
        
        # Initialize model
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the SAM3 model and processor."""
        try:
            # Check if CUDA is available (SAM3 requires CUDA)
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "❌ SAM3 requires CUDA GPU support!\n"
                    "   SAM3 will not work on macOS or CPU-only systems.\n"
                    "   Please use the OpenCV detector instead (default).\n"
                    "   Or use a system with CUDA-compatible GPU."
                )
            
            print(f"🔧 Initializing official Meta SAM3 model...")
            print(f"   Device: {self.device}")
            print(f"   ⚠️  Note: Model checkpoint will be downloaded from HuggingFace")
            print(f"   Make sure you're authenticated: hf auth login")
            print()
            
            # Build model (will auto-download checkpoint from HuggingFace)
            self.model = build_sam3_image_model(
                device=self.device,
                eval_mode=True,
                load_from_HF=True
            )
            
            # Create processor
            self.processor = Sam3Processor(
                self.model, 
                confidence_threshold=self.confidence_threshold
            )
            
            print("✅ Official Meta SAM3 model loaded successfully!")
            print()
            
        except Exception as e:
            error_msg = str(e)
            if "authentication" in error_msg.lower() or "401" in error_msg or "403" in error_msg:
                raise RuntimeError(
                    f"❌ HuggingFace authentication required!\n"
                    f"   Please run: hf auth login\n"
                    f"   Then request access to: https://huggingface.co/facebook/sam3\n"
                    f"   Original error: {e}"
                )
            else:
                raise RuntimeError(f"Failed to initialize SAM3 model: {e}")
    
    def detect_sheep(self, image_path: str) -> List[Dict]:
        """
        Detect sheep in an image using official SAM3.
        
        Args:
            image_path: Path to image file
        
        Returns:
            List of detection dictionaries with format:
            {
                "x": float,      # center x
                "y": float,      # center y
                "width": float,
                "height": float,
                "confidence": float,
                "class": "sheep"
            }
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        try:
            # Load image
            image = Image.open(image_path).convert("RGB")
            
            # Set image for inference
            self.current_inference_state = self.processor.set_image(image)
            
            # Prompt with text
            output = self.processor.set_text_prompt(
                state=self.current_inference_state,
                prompt="sheep"
            )
            
            # Extract results
            masks = output.get("masks", [])
            boxes = output.get("boxes", [])
            scores = output.get("scores", [])
            
            # Convert to detection format
            detections = self._parse_sam3_output(masks, boxes, scores, image.size)
            
            return detections
        
        except Exception as e:
            print(f"⚠️  Error detecting sheep: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def _parse_sam3_output(self, masks, boxes, scores, image_size) -> List[Dict]:
        """
        Parse SAM3 output into detection format.
        
        Args:
            masks: List of mask arrays
            boxes: List of bounding boxes
            scores: List of confidence scores
            image_size: Tuple of (width, height)
        
        Returns:
            List of detection dictionaries
        """
        detections = []
        
        try:
            w, h = image_size
            
            # Handle different output formats
            if boxes is not None and len(boxes) > 0:
                # Use boxes if available
                if isinstance(boxes, torch.Tensor):
                    boxes = boxes.cpu().numpy()
                if isinstance(scores, torch.Tensor):
                    scores = scores.cpu().numpy()
                
                for i, box in enumerate(boxes):
                    if len(box) >= 4:
                        # Box format: [x1, y1, x2, y2] or [x, y, w, h]
                        if len(box) == 4:
                            if box[2] > box[0] and box[3] > box[1]:
                                # Assume [x1, y1, x2, y2]
                                x1, y1, x2, y2 = box
                            else:
                                # Assume [x, y, w, h]
                                x, y, w_box, h_box = box
                                x1, y1 = x, y
                                x2, y2 = x + w_box, y + h_box
                        else:
                            continue
                        
                        # Calculate center and dimensions
                        center_x = (x1 + x2) / 2.0
                        center_y = (y1 + y2) / 2.0
                        width = x2 - x1
                        height = y2 - y1
                        
                        # Get confidence
                        confidence = float(scores[i]) if scores is not None and i < len(scores) else self.confidence_threshold
                        
                        detections.append({
                            "x": float(center_x),
                            "y": float(center_y),
                            "width": float(width),
                            "height": float(height),
                            "confidence": float(confidence),
                            "class": "sheep"
                        })
            
            elif masks is not None and len(masks) > 0:
                # Use masks to compute bounding boxes
                if isinstance(masks, torch.Tensor):
                    masks = masks.cpu().numpy()
                if isinstance(scores, torch.Tensor):
                    scores = scores.cpu().numpy()
                
                for i, mask in enumerate(masks):
                    # Ensure mask is 2D
                    if len(mask.shape) > 2:
                        mask = mask[0] if mask.shape[0] == 1 else mask.squeeze()
                    
                    # Resize mask if needed
                    if mask.shape[0] != h or mask.shape[1] != w:
                        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                    
                    # Find bounding box from mask
                    coords = np.where(mask > 0.5)
                    if len(coords[0]) == 0:
                        continue
                    
                    y_min, y_max = coords[0].min(), coords[0].max()
                    x_min, x_max = coords[1].min(), coords[1].max()
                    
                    # Calculate center and dimensions
                    center_x = (x_min + x_max) / 2.0
                    center_y = (y_min + y_max) / 2.0
                    width = x_max - x_min
                    height = y_max - y_min
                    
                    # Get confidence
                    confidence = float(scores[i]) if scores is not None and i < len(scores) else self.confidence_threshold
                    
                    detections.append({
                        "x": float(center_x),
                        "y": float(center_y),
                        "width": float(width),
                        "height": float(height),
                        "confidence": float(confidence),
                        "class": "sheep"
                    })
        
        except Exception as e:
            print(f"⚠️  Error parsing SAM3 output: {e}")
            import traceback
            traceback.print_exc()
        
        return detections


def detect_sheep_with_meta_sam3(image_path: str, device: str = "auto") -> List[Dict]:
    """
    Convenience function to detect sheep using official Meta SAM3.
    
    Args:
        image_path: Path to image file
        device: Device to use ('cuda', 'cpu', or 'auto')
    
    Returns:
        List of detection dictionaries
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    detector = MetaSAM3Detector(device=device)
    return detector.detect_sheep(image_path)


if __name__ == "__main__":
    """Test Meta SAM3 detection."""
    import sys
    
    print("🐑 Official Meta SAM3 Detection Test")
    print("=" * 60)
    
    # Check if SAM3 is available
    if not SAM3_META_AVAILABLE:
        print("❌ Official SAM3 not available")
        print("   Install with: pip install -e sam3_repo/")
        sys.exit(1)
    
    # Test with a sample image
    test_image = "data/frames_raw/frame_000010.jpg"
    if not os.path.exists(test_image):
        print(f"⚠️  Test image not found: {test_image}")
        print("   Using any available frame...")
        import glob
        frames = glob.glob("data/frames_raw/*.jpg")
        if frames:
            test_image = sorted(frames)[0]
        else:
            print("   No test images available")
            sys.exit(1)
    
    print(f"📸 Testing with: {test_image}")
    print()
    
    try:
        detector = MetaSAM3Detector()
        detections = detector.detect_sheep(test_image)
        
        print(f"✅ Detection complete!")
        print(f"🐑 Found {len(detections)} sheep")
        print()
        
        if detections:
            print("📋 Detections:")
            for i, det in enumerate(detections[:10], 1):
                print(f"  {i}. x={det['x']:.1f}, y={det['y']:.1f}, "
                      f"w={det['width']:.1f}, h={det['height']:.1f}, "
                      f"conf={det['confidence']:.2f}")
            if len(detections) > 10:
                print(f"  ... and {len(detections) - 10} more")
        else:
            print("  ⚠️  No sheep detected")
    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

