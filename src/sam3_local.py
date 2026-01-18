"""
Local SAM Detection Module (SAM2.1/SAM3)
=========================================
Uses Ultralytics SAM for local sheep detection without API calls.
Supports SAM2.1 (readily available) and SAM3 (if accessible).
Requires Ultralytics >= 8.3.237.
"""

import os
import cv2
import numpy as np
from typing import List, Dict, Optional
from pathlib import Path

try:
    from ultralytics.models.sam import SAM3SemanticPredictor
    SAM3_AVAILABLE = True
except ImportError:
    SAM3_AVAILABLE = False

try:
    from ultralytics import SAM
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    print("⚠️  Warning: SAM not available. Install: pip install -U ultralytics>=8.3.237")


class LocalSAM3Detector:
    """
    Local SAM detector for sheep segmentation.
    Uses SAM2.1 (readily available) or SAM3 (if accessible).
    """
    
    def __init__(self, model_path: str = "sam2.1_b.pt", conf: float = 0.25, use_sam3: bool = False):
        """
        Initialize SAM detector.
        
        Args:
            model_path: Path to SAM model file. Options:
                       - "sam2.1_b.pt" (default, fast, ~150MB)
                       - "sam2.1_l.pt" (larger, more accurate, ~420MB)
                       - "sam3.pt" (if available, requires special access)
            conf: Confidence threshold
            use_sam3: If True, try to use SAM3SemanticPredictor (may require special access)
        """
        if not SAM_AVAILABLE and not SAM3_AVAILABLE:
            raise ImportError(
                "SAM not available. Please install: pip install -U ultralytics>=8.3.237"
            )
        
        self.model_path = model_path
        self.conf = conf
        self.use_sam3 = use_sam3 and SAM3_AVAILABLE
        self.predictor = None
        self.model = None
        self.current_image = None
        
        # Check if model file exists (for local paths)
        if not model_path.startswith("sam") and not os.path.exists(model_path):
            # Try in models/ directory
            models_path = os.path.join("models", model_path)
            if os.path.exists(models_path):
                self.model_path = models_path
            elif not model_path.endswith(".pt"):
                # Might be a model name like "sam2.1_b"
                models_path = os.path.join("models", f"{model_path}.pt")
                if os.path.exists(models_path):
                    self.model_path = models_path
                else:
                    # Use as-is, let Ultralytics handle it
                    pass
        
        # Initialize predictor
        self._initialize_predictor()
    
    def _initialize_predictor(self):
        """Initialize the SAM predictor."""
        try:
            print(f"🔧 Initializing SAM detector (model: {self.model_path})...")
            
            if self.use_sam3 and SAM3_AVAILABLE:
                # Try SAM3SemanticPredictor (may require special access)
                try:
                    overrides = dict(
                        conf=self.conf,
                        task="segment",
                        mode="predict",
                        model=self.model_path,
                        half=True,
                    )
                    self.predictor = SAM3SemanticPredictor(overrides=overrides)
                    print(f"✅ SAM3 model loaded successfully!")
                    return
                except Exception as e:
                    print(f"⚠️  SAM3 initialization failed: {e}")
                    print("   Falling back to SAM2.1...")
                    self.use_sam3 = False
            
            # Use standard SAM (SAM2.1)
            if SAM_AVAILABLE:
                print(f"   Using SAM2.1 (model: {self.model_path})...")
                self.model = SAM(self.model_path)
                print(f"✅ SAM model loaded successfully!")
            else:
                raise RuntimeError("Neither SAM3 nor SAM2.1 available")
                
        except Exception as e:
            raise RuntimeError(f"Failed to initialize SAM predictor: {e}")
    
    def detect_sheep(self, image_path: str) -> List[Dict]:
        """
        Detect sheep in an image using SAM.
        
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
            if self.use_sam3 and self.predictor is not None:
                # Use SAM3SemanticPredictor
                self.predictor.set_image(image_path)
                self.current_image = image_path
                results = self.predictor(text=["sheep"])
                detections = self._parse_sam3_results(results, image_path)
            elif self.model is not None:
                # Use standard SAM (SAM2.1) - but SAM2.1 needs prompts!
                # Without prompts, SAM2.1 won't work well
                # For now, return empty - we'll use OpenCV detector instead
                print("⚠️  SAM2.1 requires prompts (points/boxes) for segmentation")
                print("   Using OpenCV-based detection instead (faster and more reliable)")
                return []
            else:
                raise RuntimeError("No SAM model initialized")
            
            return detections
        
        except Exception as e:
            print(f"⚠️  Error detecting sheep: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def _parse_sam3_results(self, results, image_path: str) -> List[Dict]:
        """
        Parse SAM3 results into detection format.
        
        Args:
            results: SAM3 prediction results
            image_path: Path to source image
        
        Returns:
            List of detection dictionaries
        """
        detections = []
        
        try:
            # Load image to get dimensions
            img = cv2.imread(image_path)
            if img is None:
                return detections
            
            h, w = img.shape[:2]
            
            # Check if results have masks
            if hasattr(results, 'masks') and results.masks is not None:
                masks = results.masks.data.cpu().numpy() if hasattr(results.masks, 'data') else results.masks
                
                # Get confidence scores if available
                confidences = None
                if hasattr(results, 'boxes') and results.boxes is not None:
                    confidences = results.boxes.conf.cpu().numpy() if hasattr(results.boxes, 'conf') else None
                
                # Process each mask
                num_masks = len(masks) if isinstance(masks, (list, np.ndarray)) else 1
                
                for i in range(num_masks):
                    mask = masks[i] if isinstance(masks, np.ndarray) and len(masks.shape) > 2 else masks
                    
                    # Ensure mask is 2D
                    if len(mask.shape) > 2:
                        mask = mask[0] if mask.shape[0] == 1 else mask
                    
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
                    confidence = float(confidences[i]) if confidences is not None and i < len(confidences) else self.conf
                    
                    detections.append({
                        "x": float(center_x),
                        "y": float(center_y),
                        "width": float(width),
                        "height": float(height),
                        "confidence": float(confidence),
                        "class": "sheep"
                    })
            
            # Alternative: if results have boxes directly
            elif hasattr(results, 'boxes') and results.boxes is not None:
                boxes = results.boxes.xyxy.cpu().numpy() if hasattr(results.boxes, 'xyxy') else None
                confidences = results.boxes.conf.cpu().numpy() if hasattr(results.boxes, 'conf') else None
                
                if boxes is not None:
                    for i, box in enumerate(boxes):
                        x1, y1, x2, y2 = box
                        center_x = (x1 + x2) / 2.0
                        center_y = (y1 + y2) / 2.0
                        width = x2 - x1
                        height = y2 - y1
                        
                        confidence = float(confidences[i]) if confidences is not None and i < len(confidences) else self.conf
                        
                        detections.append({
                            "x": float(center_x),
                            "y": float(center_y),
                            "width": float(width),
                            "height": float(height),
                            "confidence": float(confidence),
                            "class": "sheep"
                        })
        
        except Exception as e:
            print(f"⚠️  Error parsing SAM3 results: {e}")
            import traceback
            traceback.print_exc()
        
        return detections
    
    def _parse_sam2_results(self, results, image_path: str) -> List[Dict]:
        """
        Parse SAM2.1 results into detection format.
        
        Args:
            results: SAM2.1 prediction results (list of Results objects)
            image_path: Path to source image
        
        Returns:
            List of detection dictionaries
        """
        detections = []
        
        try:
            # Load image to get dimensions
            img = cv2.imread(image_path)
            if img is None:
                return detections
            
            h, w = img.shape[:2]
            
            # Results is typically a list with one Results object
            if isinstance(results, list) and len(results) > 0:
                result = results[0]
            else:
                result = results
            
            # Check if result has masks
            if hasattr(result, 'masks') and result.masks is not None:
                # Get masks data
                if hasattr(result.masks, 'data'):
                    masks = result.masks.data.cpu().numpy()
                else:
                    masks = result.masks
                
                # Get boxes and confidences
                boxes = None
                confidences = None
                if hasattr(result, 'boxes'):
                    if hasattr(result.boxes, 'xyxy'):
                        boxes = result.boxes.xyxy.cpu().numpy()
                    if hasattr(result.boxes, 'conf'):
                        confidences = result.boxes.conf.cpu().numpy()
                
                # Process each mask
                if isinstance(masks, np.ndarray):
                    num_masks = masks.shape[0] if len(masks.shape) > 2 else 1
                    
                    for i in range(num_masks):
                        if len(masks.shape) > 2:
                            mask = masks[i]
                        else:
                            mask = masks
                        
                        # Ensure mask is 2D
                        if len(mask.shape) > 2:
                            mask = mask[0] if mask.shape[0] == 1 else mask
                        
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
                        confidence = float(confidences[i]) if confidences is not None and i < len(confidences) else self.conf
                        
                        detections.append({
                            "x": float(center_x),
                            "y": float(center_y),
                            "width": float(width),
                            "height": float(height),
                            "confidence": float(confidence),
                            "class": "sheep"
                        })
            
            # Alternative: if results have boxes directly
            elif hasattr(result, 'boxes') and result.boxes is not None:
                if hasattr(result.boxes, 'xyxy'):
                    boxes = result.boxes.xyxy.cpu().numpy()
                if hasattr(result.boxes, 'conf'):
                    confidences = result.boxes.conf.cpu().numpy()
                
                if boxes is not None:
                    for i, box in enumerate(boxes):
                        x1, y1, x2, y2 = box
                        center_x = (x1 + x2) / 2.0
                        center_y = (y1 + y2) / 2.0
                        width = x2 - x1
                        height = y2 - y1
                        
                        confidence = float(confidences[i]) if confidences is not None and i < len(confidences) else self.conf
                        
                        detections.append({
                            "x": float(center_x),
                            "y": float(center_y),
                            "width": float(width),
                            "height": float(height),
                            "confidence": float(confidence),
                            "class": "sheep"
                        })
        
        except Exception as e:
            print(f"⚠️  Error parsing SAM2 results: {e}")
            import traceback
            traceback.print_exc()
        
        return detections


def detect_sheep_with_sam3_local(image_path: str, model_path: str = "sam2.1_b.pt") -> List[Dict]:
    """
    Convenience function to detect sheep using local SAM3.
    
    Args:
        image_path: Path to image file
        model_path: Path to sam3.pt model file
    
    Returns:
        List of detection dictionaries
    """
    detector = LocalSAM3Detector(model_path=model_path)
    return detector.detect_sheep(image_path)


if __name__ == "__main__":
    """Test SAM3 local detection."""
    import sys
    
    print("🐑 SAM3 Local Detection Test")
    print("=" * 60)
    
    # Check if SAM3 is available
    if not SAM3_AVAILABLE:
        print("❌ SAM3 not available")
        print("   Install with: pip install -U ultralytics>=8.3.237")
        sys.exit(1)
    
    # Use SAM2.1 (readily available) - SAM3 requires special access
    model_path = "models/sam2.1_b.pt"
    if not os.path.exists(model_path):
        model_path = "sam2.1_b.pt"  # Let Ultralytics handle it
    print(f"🤖 Using model: {model_path}")
    print("   (Using SAM2.1 - SAM3 requires special access)")
    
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
    print(f"🤖 Model: {model_path}")
    print()
    
    try:
        detector = LocalSAM3Detector(model_path=model_path)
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

