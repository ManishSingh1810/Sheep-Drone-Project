"""
Roboflow Inference
==================
Runs inference on frames using Roboflow workflow API.
"""

import os
import tempfile
from typing import List, Dict
from inference_sdk import InferenceHTTPClient
from src.config import get_roboflow_config


class RoboflowInference:
    """Handles Roboflow workflow inference."""
    
    def __init__(self, api_key: str, workspace_name: str, workflow_id: str):
        """Initialize Roboflow client."""
        self.client = InferenceHTTPClient(
            api_url="https://serverless.roboflow.com",
            api_key=api_key
        )
        self.workspace_name = workspace_name
        self.workflow_id = workflow_id
    
    def infer_image(self, image_path: str) -> Dict:
        """
        Run inference on a single image.
        
        Args:
            image_path: Path to image file
        
        Returns:
            Detection results
        """
        if not os.path.exists(image_path):
            return {'error': f'Image not found: {image_path}'}
        
        try:
            result = self.client.run_workflow(
                workspace_name=self.workspace_name,
                workflow_id=self.workflow_id,
                images={"image": image_path},
                use_cache=True
            )
            
            return {'success': True, 'result': result}
        except Exception as e:
            return {'error': str(e)}
    
    def infer_batch(self, image_paths: List[str]) -> List[Dict]:
        """
        Run inference on multiple images.
        
        Args:
            image_paths: List of image paths
        
        Returns:
            List of results
        """
        results = []
        for i, img_path in enumerate(image_paths, 1):
            print(f"[{i}/{len(image_paths)}] Processing {os.path.basename(img_path)}...")
            result = self.infer_image(img_path)
            results.append(result)
        return results


if __name__ == "__main__":
    # Example usage
    API_KEY, WORKSPACE_NAME, WORKFLOW_ID = get_roboflow_config()
    
    inferencer = RoboflowInference(API_KEY, WORKSPACE_NAME, WORKFLOW_ID)
    
    # Test on single image
    # result = inferencer.infer_image("data/frames_raw/frame_000010.jpg")
    # print(result)

