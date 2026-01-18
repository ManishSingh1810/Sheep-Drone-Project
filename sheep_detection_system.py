"""
Sheep Detection System for Robot Dog Integration
================================================
Image-based detection using Roboflow SAM3 workflow.
Extracts unique sheep locations for robot navigation.
"""

import cv2
import numpy as np
import os
import tempfile
from typing import List, Dict, Tuple
from collections import defaultdict
from inference_sdk import InferenceHTTPClient
from src.config import get_roboflow_config


class SheepDetectionSystem:
    """
    Main sheep detection system for robot dog integration.
    Processes images and extracts unique sheep locations.
    """
    
    def __init__(self, api_key: str, workspace_name: str, workflow_id: str):
        """
        Initialize detection system.
        
        Args:
            api_key: Roboflow API key
            workspace_name: Workspace name
            workflow_id: Workflow ID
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
        
        # Global sheep registry (across all images)
        self.all_sheep_registry = {}  # {sheep_id: {'locations': [...], 'first_seen': image_name}}
        self.next_sheep_id = 1
        
        # Image processing stats
        self.processed_images = []
        self.total_unique_sheep = 0
    
    def detect_sheep_in_image(self, image_path: str, image_name: str = None) -> Dict:
        """
        Detect sheep in a single image.
        
        Args:
            image_path: Path to image file
            image_name: Optional name for this image (for tracking)
        
        Returns:
            Dictionary with detections and locations
        """
        if not os.path.exists(image_path):
            return {'error': f'Image not found: {image_path}'}
        
        if image_name is None:
            image_name = os.path.basename(image_path)
        
        # Read image to get dimensions
        img = cv2.imread(image_path)
        if img is None:
            return {'error': f'Could not read image: {image_path}'}
        
        h, w = img.shape[:2]
        
        try:
            # Call Roboflow workflow
            result = self.client.run_workflow(
                workspace_name=self.workspace_name,
                workflow_id=self.workflow_id,
                images={"image": image_path},
                use_cache=True
            )
            
            # Parse results
            detections = self._parse_workflow_result(result, (h, w))
            
            # Register unique sheep (deduplicate across images)
            unique_sheep = self._register_unique_sheep(detections, image_name, (w, h))
            
            return {
                'image_name': image_name,
                'image_size': (w, h),
                'raw_detections': len(detections),
                'unique_sheep': len(unique_sheep),
                'sheep_locations': unique_sheep,
                'success': True
            }
        
        except Exception as e:
            return {'error': str(e), 'image_name': image_name}
    
    def _parse_workflow_result(self, result, image_shape: Tuple[int, int]) -> List[Dict]:
        """Parse Roboflow workflow result."""
        detections = []
        h, w = image_shape
        
        # Parse results - handle nested structure
        predictions = []
        
        if isinstance(result, list) and len(result) > 0:
            first_item = result[0]
            if isinstance(first_item, dict) and 'predictions' in first_item:
                pred_data = first_item['predictions']
                if isinstance(pred_data, dict) and 'predictions' in pred_data:
                    predictions = pred_data['predictions']
                elif isinstance(pred_data, list):
                    predictions = pred_data
        
        # Process each detection
        for pred in predictions:
            if not isinstance(pred, dict):
                continue
            
            # Extract coordinates
            if 'x' in pred and 'y' in pred:
                x = float(pred['x'])
                y = float(pred['y'])
                width = float(pred.get('width', 50))
                height = float(pred.get('height', 50))
                
                # Convert to pixel coordinates
                x1 = int(x - width / 2)
                y1 = int(y - height / 2)
                x2 = int(x + width / 2)
                y2 = int(y + height / 2)
                
                # Clamp to image bounds
                x1 = max(0, min(x1, w))
                y1 = max(0, min(y1, h))
                x2 = max(0, min(x2, w))
                y2 = max(0, min(y2, h))
                
                confidence = float(pred.get('confidence', 0.9))
                
                # Get center point (normalized 0-1 for location)
                center_x = x / w if w > 0 else 0.5
                center_y = y / h if h > 0 else 0.5
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'center_pixel': (int(x), int(y)),
                    'center_normalized': (center_x, center_y),
                    'confidence': confidence,
                    'area': width * height,
                    'width': width,
                    'height': height
                })
        
        return detections
    
    def _register_unique_sheep(self, detections: List[Dict], image_name: str, 
                               image_size: Tuple[int, int]) -> List[Dict]:
        """
        Register sheep and deduplicate across images.
        Uses spatial clustering to identify same sheep in different images.
        """
        w, h = image_size
        unique_sheep = []
        
        # Distance threshold for considering sheep as "same" (normalized)
        # If two detections are within this distance, they're the same sheep
        distance_threshold = 0.05  # 5% of image size
        
        for det in detections:
            center_norm = det['center_normalized']
            
            # Try to match with existing sheep
            matched = False
            min_distance = float('inf')
            matched_id = None
            
            for sheep_id, sheep_data in self.all_sheep_registry.items():
                # Check all locations this sheep was seen
                for loc in sheep_data['locations']:
                    # Calculate distance (normalized)
                    dist = np.sqrt(
                        (center_norm[0] - loc['center_normalized'][0])**2 +
                        (center_norm[1] - loc['center_normalized'][1])**2
                    )
                    
                    if dist < distance_threshold and dist < min_distance:
                        min_distance = dist
                        matched_id = sheep_id
                        matched = True
            
            if matched:
                # Update existing sheep
                sheep_id = matched_id
                self.all_sheep_registry[sheep_id]['locations'].append({
                    'image_name': image_name,
                    'center_pixel': det['center_pixel'],
                    'center_normalized': det['center_normalized'],
                    'bbox': det['bbox'],
                    'confidence': det['confidence']
                })
            else:
                # New unique sheep
                sheep_id = self.next_sheep_id
                self.next_sheep_id += 1
                
                self.all_sheep_registry[sheep_id] = {
                    'sheep_id': sheep_id,
                    'first_seen': image_name,
                    'locations': [{
                        'image_name': image_name,
                        'center_pixel': det['center_pixel'],
                        'center_normalized': det['center_normalized'],
                        'bbox': det['bbox'],
                        'confidence': det['confidence']
                    }]
                }
                self.total_unique_sheep += 1
            
            # Add to return list
            unique_sheep.append({
                'sheep_id': sheep_id,
                'center_pixel': det['center_pixel'],
                'center_normalized': det['center_normalized'],
                'bbox': det['bbox'],
                'confidence': det['confidence'],
                'is_new': not matched
            })
        
        return unique_sheep
    
    def process_image_folder(self, folder_path: str) -> Dict:
        """
        Process all images in a folder.
        
        Args:
            folder_path: Path to folder containing images
        
        Returns:
            Summary of all detections
        """
        if not os.path.exists(folder_path):
            return {'error': f'Folder not found: {folder_path}'}
        
        # Find all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        
        for file in os.listdir(folder_path):
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_files.append(os.path.join(folder_path, file))
        
        image_files.sort()
        
        print(f"\n📸 Found {len(image_files)} images to process")
        print("=" * 60)
        
        results = []
        for i, img_path in enumerate(image_files, 1):
            img_name = os.path.basename(img_path)
            print(f"[{i}/{len(image_files)}] Processing {img_name}...", end=' ', flush=True)
            
            result = self.detect_sheep_in_image(img_path, img_name)
            results.append(result)
            
            if 'error' in result:
                print(f"❌ Error: {result['error']}")
            else:
                print(f"✅ Found {result['unique_sheep']} sheep (raw: {result['raw_detections']})")
        
        # Summary
        total_raw = sum(r.get('raw_detections', 0) for r in results if 'raw_detections' in r)
        
        return {
            'total_images': len(image_files),
            'processed_images': len([r for r in results if r.get('success')]),
            'total_raw_detections': total_raw,
            'total_unique_sheep': self.total_unique_sheep,
            'sheep_registry': self.all_sheep_registry,
            'results': results
        }
    
    def get_all_sheep_locations(self) -> Dict:
        """
        Get all unique sheep locations across all processed images.
        
        Returns:
            Dictionary with all sheep and their locations
        """
        return {
            'total_unique_sheep': self.total_unique_sheep,
            'sheep': self.all_sheep_registry
        }
    
    def get_sheep_map(self, reference_image_size: Tuple[int, int] = None) -> Dict:
        """
        Create a map of all sheep locations.
        Can be used for robot navigation.
        
        Args:
            reference_image_size: (width, height) for coordinate normalization
        
        Returns:
            Map with sheep positions
        """
        sheep_map = {
            'total_sheep': self.total_unique_sheep,
            'sheep_positions': []
        }
        
        for sheep_id, sheep_data in self.all_sheep_registry.items():
            # Get most recent or average location
            locations = sheep_data['locations']
            if locations:
                # Use most recent location
                latest = locations[-1]
                
                sheep_map['sheep_positions'].append({
                    'sheep_id': sheep_id,
                    'center_pixel': latest['center_pixel'],
                    'center_normalized': latest['center_normalized'],
                    'confidence': latest['confidence'],
                    'seen_in_images': len(locations)
                })
        
        return sheep_map


if __name__ == "__main__":
    # Configuration
    API_KEY, WORKSPACE_NAME, WORKFLOW_ID = get_roboflow_config()
    
    # Initialize system
    detector = SheepDetectionSystem(API_KEY, WORKSPACE_NAME, WORKFLOW_ID)
    
    # Example: Process a folder of images
    # detector.process_image_folder("drone_images/")
    
    # Example: Process single image
    # result = detector.detect_sheep_in_image("image.jpg")
    # print(result)
    
    print("\n✅ Sheep Detection System initialized!")
    print("Use detector.process_image_folder() or detector.detect_sheep_in_image()")

