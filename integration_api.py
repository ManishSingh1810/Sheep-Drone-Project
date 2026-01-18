"""
Integration API for Robot Dog System
=====================================
Main interface for connecting detection system with robot dog.
Provides functions to get sheep locations and send commands.
"""

import json
import numpy as np
from typing import Dict, List, Optional
from sheep_detection_system import SheepDetectionSystem
from robot_navigation import RobotNavigationSystem, Direction
from src.config import get_roboflow_config


class RobotDogIntegration:
    """
    Main integration class connecting sheep detection with robot navigation.
    """
    
    def __init__(self, api_key: str, workspace_name: str, workflow_id: str,
                 robot_start_position: tuple = (0.5, 0.5), robot_start_heading: float = 0.0):
        """
        Initialize integration system.
        
        Args:
            api_key: Roboflow API key
            workspace_name: Workspace name
            workflow_id: Workflow ID
            robot_start_position: Starting position of robot (normalized)
            robot_start_heading: Starting heading of robot (degrees)
        """
        self.detector = SheepDetectionSystem(api_key, workspace_name, workflow_id)
        self.navigator = RobotNavigationSystem(robot_start_position, robot_start_heading)
        
        self.shelter_position = (0.9, 0.9)  # Default shelter location
        self.gathered_sheep = set()  # Track which sheep have been gathered
    
    def process_drone_images(self, image_folder: str) -> Dict:
        """
        Process all drone images and detect sheep.
        
        Args:
            image_folder: Path to folder containing drone images
        
        Returns:
            Processing results
        """
        result = self.detector.process_image_folder(image_folder)
        return result
    
    def get_sheep_locations(self) -> Dict:
        """
        Get all detected sheep locations.
        
        Returns:
            Dictionary with sheep positions
        """
        sheep_map = self.detector.get_sheep_map()
        return {
            'total_sheep': sheep_map['total_sheep'],
            'sheep': sheep_map.get('sheep_positions', []),
            'sheep_positions': sheep_map.get('sheep_positions', []),  # Alias for compatibility
            'ready_for_navigation': True
        }
    
    def get_next_navigation_command(self, target_sheep_id: Optional[int] = None) -> Dict:
        """
        Get next navigation command for robot dog.
        
        Args:
            target_sheep_id: Specific sheep ID to target, or None for nearest
        
        Returns:
            Navigation command
        """
        sheep_map = self.detector.get_sheep_map()
        sheep_locations = sheep_map['sheep_positions']
        
        # Filter out already gathered sheep
        available_sheep = [s for s in sheep_locations if s['sheep_id'] not in self.gathered_sheep]
        
        if not available_sheep:
            return {
                'command': Direction.STOP.value,
                'message': 'All sheep gathered!',
                'status': 'complete'
            }
        
        # Select target sheep
        if target_sheep_id:
            target_sheep = next((s for s in available_sheep if s['sheep_id'] == target_sheep_id), None)
            if not target_sheep:
                return {
                    'command': Direction.STOP.value,
                    'message': f'Sheep {target_sheep_id} not found or already gathered',
                    'status': 'error'
                }
        else:
            # Find nearest sheep
            target_sheep = min(available_sheep, key=lambda s: 
                self._distance_to_robot(s['center_normalized']))
        
        # Generate command
        command = self.navigator.generate_simple_command(target_sheep)
        command['target_sheep_id'] = target_sheep['sheep_id']
        command['target_position'] = target_sheep['center_normalized']
        command['status'] = 'navigating'
        
        return command
    
    def mark_sheep_gathered(self, sheep_id: int):
        """Mark a sheep as gathered."""
        self.gathered_sheep.add(sheep_id)
    
    def navigate_to_shelter(self) -> List[Dict]:
        """
        Generate commands to navigate robot to shelter with gathered sheep.
        
        Returns:
            List of navigation commands
        """
        commands = []
        
        # Navigate to shelter position
        shelter_pos = np.array(self.shelter_position)
        nav_commands = self.navigator._navigate_to_position(shelter_pos, "shelter")
        commands.extend(nav_commands)
        
        commands.append({
            'command': Direction.STOP.value,
            'message': 'Arrived at shelter',
            'status': 'at_shelter'
        })
        
        return commands
    
    def get_system_status(self) -> Dict:
        """
        Get current system status.
        
        Returns:
            Status information
        """
        sheep_map = self.detector.get_sheep_map()
        
        return {
            'total_sheep_detected': sheep_map['total_sheep'],
            'sheep_gathered': len(self.gathered_sheep),
            'sheep_remaining': sheep_map['total_sheep'] - len(self.gathered_sheep),
            'robot_position': self.navigator.robot_position.tolist(),
            'robot_heading': self.navigator.robot_heading,
            'status': 'ready' if sheep_map['total_sheep'] > 0 else 'no_sheep_detected'
        }
    
    def _distance_to_robot(self, position: tuple) -> float:
        """Calculate distance from position to robot."""
        pos = np.array(position)
        return np.linalg.norm(pos - self.navigator.robot_position)
    
    def set_shelter_position(self, position: tuple):
        """Set shelter location."""
        self.shelter_position = position
    
    def reset_gathered_sheep(self):
        """Reset gathered sheep list (for new run)."""
        self.gathered_sheep.clear()


# Convenience functions for robot communication
def get_sheep_locations_api(integration: RobotDogIntegration) -> str:
    """Get sheep locations as JSON string (for API)."""
    locations = integration.get_sheep_locations()
    return json.dumps(locations, indent=2)


def get_next_command_api(integration: RobotDogIntegration) -> str:
    """Get next command as JSON string (for API)."""
    command = integration.get_next_navigation_command()
    return json.dumps(command, indent=2)


def send_command_to_robot(command: Dict) -> bool:
    """
    Send command to robot dog.
    This is a placeholder - implement actual robot communication here.
    
    Args:
        command: Command dictionary
    
    Returns:
        True if command sent successfully
    """
    # TODO: Implement actual robot communication
    # Examples:
    # - ROS topic publishing
    # - HTTP API call to robot
    # - Serial/USB communication
    # - MQTT message
    
    print(f"🤖 Sending command to robot: {command['command']}")
    print(f"   Message: {command.get('message', '')}")
    
    # Placeholder - return True for simulation
    return True


if __name__ == "__main__":
    # Example usage
    API_KEY, WORKSPACE_NAME, WORKFLOW_ID = get_roboflow_config()
    
    # Initialize system
    system = RobotDogIntegration(API_KEY, WORKSPACE_NAME, WORKFLOW_ID)
    
    print("✅ Robot Dog Integration System initialized!")
    print("\nUsage:")
    print("1. system.process_drone_images('drone_images/')  # Process images")
    print("2. system.get_sheep_locations()                 # Get sheep positions")
    print("3. system.get_next_navigation_command()         # Get robot command")
    print("4. send_command_to_robot(command)               # Send to robot")

