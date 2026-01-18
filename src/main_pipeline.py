"""
Main Pipeline
=============
Main pipeline that orchestrates the entire sheep herding system.
"""

import os
import sys
from typing import Dict, List

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.frame_extractor import extract_frames
from src.inference_roboflow import RoboflowInference
from src.herd_logic import HerdLogic
from src.dog_interface import RobotDogInterface, Command
from sheep_detection_system import SheepDetectionSystem
from robot_navigation import RobotNavigationSystem
from src.config import get_roboflow_config


class SheepHerdingPipeline:
    """
    Main pipeline for sheep herding system.
    Orchestrates all components.
    """
    
    def __init__(self, api_key: str, workspace_name: str, workflow_id: str):
        """
        Initialize pipeline.
        
        Args:
            api_key: Roboflow API key
            workspace_name: Roboflow workspace
            workflow_id: Roboflow workflow ID
        """
        # Initialize components
        self.detector = SheepDetectionSystem(api_key, workspace_name, workflow_id)
        self.inferencer = RoboflowInference(api_key, workspace_name, workflow_id)
        self.herd_logic = HerdLogic()
        self.navigator = RobotNavigationSystem()
        self.robot = RobotDogInterface()
        
        self.processed_images = []
    
    def extract_video_frames(self, video_path: str, output_dir: str = "data/frames_raw",
                            frame_interval: int = 10):
        """Extract frames from video."""
        print("📹 Step 1: Extracting frames from video...")
        extract_frames(video_path, output_dir, frame_interval)
        print("✅ Frame extraction complete!\n")
    
    def detect_sheep(self, images_folder: str = "data/frames_raw") -> Dict:
        """Detect sheep in images."""
        print("🐑 Step 2: Detecting sheep in images...")
        result = self.detector.process_image_folder(images_folder)
        
        if 'error' not in result:
            print(f"✅ Found {result['total_unique_sheep']} unique sheep")
            print(f"   (from {result['total_raw_detections']} raw detections)\n")
        
        return result
    
    def plan_herding(self, robot_position: tuple = (0.5, 0.5)) -> List[Dict]:
        """Plan herding strategy."""
        print("🗺️  Step 3: Planning herding strategy...")
        
        sheep_map = self.detector.get_sheep_map()
        sheep_locations = sheep_map.get('sheep_positions', [])
        
        # Update navigator position
        self.navigator.update_robot_position(robot_position)
        
        # Plan path
        path = self.herd_logic.plan_gathering_path(sheep_locations, robot_position)
        
        print(f"✅ Planned path with {len(path)} gathering targets\n")
        return path
    
    def execute_herding(self, path: List[Dict], auto_execute: bool = False):
        """
        Execute herding plan.
        
        Args:
            path: Planned gathering path
            auto_execute: If True, automatically send commands to robot
        """
        print("🤖 Step 4: Executing herding plan...")
        
        if not self.robot.connected:
            if auto_execute:
                self.robot.connect()
            else:
                print("⚠️  Robot not connected. Commands will be simulated.")
        
        for i, target in enumerate(path, 1):
            print(f"\n   Target {i}/{len(path)}: {target['type']}")
            print(f"   Sheep count: {target['sheep_count']}")
            print(f"   Distance: {target['distance']:.3f}")
            
            # Generate navigation commands
            target_pos = target['target']
            commands = self.navigator._navigate_to_position(
                self.navigator.robot_position,  # Will be updated
                f"group_{i}"
            )
            
            # Execute commands
            for cmd in commands[:3]:  # Show first 3 commands
                print(f"      → {cmd['command']}")
                
                if auto_execute and self.robot.connected:
                    self.robot.send_command(cmd)
            
            # Mark sheep as gathered
            for sheep_id in target.get('sheep_ids', []):
                self.herd_logic.mark_gathered(sheep_id)
                self.detector.all_sheep_registry.get(sheep_id, {}).get('locations', [])
        
        print("\n✅ Herding execution complete!")
    
    def navigate_to_shelter(self, auto_execute: bool = False):
        """Navigate robot to shelter."""
        print("🏠 Step 5: Navigating to shelter...")
        
        shelter_pos = self.herd_logic.shelter_position
        commands = self.navigator._navigate_to_position(
            self.navigator.robot_position,
            "shelter"
        )
        
        for cmd in commands:
            print(f"   → {cmd['command']}")
            if auto_execute and self.robot.connected:
                self.robot.send_command(cmd)
        
        print("✅ Arrived at shelter!")
    
    def run_full_pipeline(self, video_path: str, auto_execute: bool = False):
        """
        Run complete pipeline from video to herding.
        
        Args:
            video_path: Path to drone video
            auto_execute: If True, send commands to robot
        """
        print("=" * 70)
        print("🚀 Starting Full Sheep Herding Pipeline")
        print("=" * 70)
        
        # Step 1: Extract frames
        self.extract_video_frames(video_path)
        
        # Step 2: Detect sheep
        detection_result = self.detect_sheep()
        
        if 'error' in detection_result:
            print(f"❌ Error in detection: {detection_result['error']}")
            return
        
        # Step 3: Plan herding
        path = self.plan_herding()
        
        if not path:
            print("⚠️  No sheep to gather!")
            return
        
        # Step 4: Execute herding
        self.execute_herding(path, auto_execute)
        
        # Step 5: Navigate to shelter
        self.navigate_to_shelter(auto_execute)
        
        print("\n" + "=" * 70)
        print("✅ Pipeline Complete!")
        print("=" * 70)


if __name__ == "__main__":
    # Configuration
    API_KEY, WORKSPACE_NAME, WORKFLOW_ID = get_roboflow_config()
    
    # Initialize pipeline
    pipeline = SheepHerdingPipeline(API_KEY, WORKSPACE_NAME, WORKFLOW_ID)
    
    # Run full pipeline
    # pipeline.run_full_pipeline("videos/farm_drone2.mp4", auto_execute=False)
    
    print("✅ Pipeline initialized!")
    print("Run: pipeline.run_full_pipeline('videos/farm_drone2.mp4')")

