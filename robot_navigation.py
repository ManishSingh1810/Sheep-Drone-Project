"""
Robot Dog Navigation System
===========================
Generates navigation commands for robot dog to gather sheep.
Converts sheep locations to movement commands.
"""

import numpy as np
from typing import List, Dict, Tuple
from enum import Enum


class Direction(Enum):
    """Robot movement directions."""
    FORWARD = "forward"
    BACKWARD = "backward"
    LEFT = "left"
    RIGHT = "right"
    STOP = "stop"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"


class RobotNavigationSystem:
    """
    Generates navigation commands for robot dog based on sheep locations.
    """
    
    def __init__(self, robot_position: Tuple[float, float] = (0.5, 0.5), 
                 robot_heading: float = 0.0):
        """
        Initialize navigation system.
        
        Args:
            robot_position: Current robot position (normalized 0-1, x, y)
            robot_heading: Current robot heading in degrees (0 = facing right, 90 = up)
        """
        self.robot_position = np.array(robot_position)
        self.robot_heading = robot_heading  # degrees
        self.command_history = []
        
    def update_robot_position(self, position: Tuple[float, float], heading: float = None):
        """Update robot's current position and heading."""
        self.robot_position = np.array(position)
        if heading is not None:
            self.robot_heading = heading
    
    def calculate_path_to_sheep(self, sheep_locations: List[Dict], 
                                strategy: str = "nearest") -> List[Dict]:
        """
        Calculate path to gather all sheep.
        
        Args:
            sheep_locations: List of sheep locations with 'center_normalized'
            strategy: 'nearest' (go to closest first) or 'group' (gather groups)
        
        Returns:
            List of navigation commands
        """
        if not sheep_locations:
            return [{'command': Direction.STOP.value, 'reason': 'No sheep to gather'}]
        
        commands = []
        
        if strategy == "nearest":
            # Sort sheep by distance from robot
            sheep_with_distances = []
            for sheep in sheep_locations:
                sheep_pos = np.array(sheep['center_normalized'])
                distance = np.linalg.norm(sheep_pos - self.robot_position)
                sheep_with_distances.append((distance, sheep))
            
            sheep_with_distances.sort(key=lambda x: x[0])
            
            # Generate commands to reach each sheep
            for distance, sheep in sheep_with_distances:
                sheep_pos = np.array(sheep['center_normalized'])
                commands.extend(self._navigate_to_position(sheep_pos, sheep.get('sheep_id')))
        
        elif strategy == "group":
            # Group nearby sheep and navigate to groups
            groups = self._cluster_sheep(sheep_locations)
            
            for group in groups:
                # Calculate group center
                group_center = np.mean([np.array(s['center_normalized']) for s in group], axis=0)
                commands.extend(self._navigate_to_position(group_center, f"group_{len(group)}"))
        
        return commands
    
    def _navigate_to_position(self, target_position: np.ndarray, target_id: str = None) -> List[Dict]:
        """
        Generate commands to navigate to a target position.
        
        Args:
            target_position: Target position (normalized 0-1)
            target_id: Identifier for target (for logging)
        
        Returns:
            List of navigation commands
        """
        commands = []
        
        # Calculate direction to target
        direction_vector = target_position - self.robot_position
        distance = np.linalg.norm(direction_vector)
        
        # If very close, stop
        if distance < 0.02:  # 2% of image size
            commands.append({
                'command': Direction.STOP.value,
                'target': target_id,
                'distance': distance
            })
            return commands
        
        # Calculate angle to target
        target_angle = np.degrees(np.arctan2(direction_vector[1], direction_vector[0]))
        
        # Normalize angle to 0-360
        if target_angle < 0:
            target_angle += 360
        
        # Calculate angle difference
        angle_diff = target_angle - self.robot_heading
        
        # Normalize angle difference to -180 to 180
        if angle_diff > 180:
            angle_diff -= 360
        elif angle_diff < -180:
            angle_diff += 360
        
        # Turn towards target if needed
        turn_threshold = 10  # degrees
        if abs(angle_diff) > turn_threshold:
            if angle_diff > 0:
                turn_commands = self._generate_turn_commands(abs(angle_diff), 'right')
            else:
                turn_commands = self._generate_turn_commands(abs(angle_diff), 'left')
            commands.extend(turn_commands)
            # Update heading after turn
            self.robot_heading = target_angle
        
        # Move forward towards target
        move_distance = min(distance, 0.1)  # Move in small increments
        forward_commands = self._generate_move_commands(move_distance, 'forward')
        commands.extend(forward_commands)
        
        # Update robot position (simulated)
        direction_unit = direction_vector / distance if distance > 0 else np.array([0, 0])
        self.robot_position += direction_unit * move_distance
        
        return commands
    
    def _generate_turn_commands(self, angle: float, direction: str) -> List[Dict]:
        """Generate turn commands."""
        commands = []
        
        # Break large turns into smaller ones
        turn_increment = 15  # degrees per turn command
        
        num_turns = int(angle / turn_increment)
        remainder = angle % turn_increment
        
        for _ in range(num_turns):
            commands.append({
                'command': Direction.TURN_LEFT.value if direction == 'left' else Direction.TURN_RIGHT.value,
                'angle': turn_increment,
                'reason': 'Turning towards target'
            })
        
        if remainder > 5:  # Only turn if significant
            commands.append({
                'command': Direction.TURN_LEFT.value if direction == 'left' else Direction.TURN_RIGHT.value,
                'angle': remainder,
                'reason': 'Fine adjustment'
            })
        
        return commands
    
    def _generate_move_commands(self, distance: float, direction: str) -> List[Dict]:
        """Generate movement commands."""
        commands = []
        
        # Break movement into steps
        step_size = 0.05  # 5% of image per step
        num_steps = int(distance / step_size)
        
        for _ in range(num_steps):
            commands.append({
                'command': Direction.FORWARD.value if direction == 'forward' else Direction.BACKWARD.value,
                'distance': step_size,
                'reason': 'Moving towards target'
            })
        
        # Final step for remainder
        remainder = distance % step_size
        if remainder > 0.01:
            commands.append({
                'command': Direction.FORWARD.value if direction == 'forward' else Direction.BACKWARD.value,
                'distance': remainder,
                'reason': 'Final approach'
            })
        
        return commands
    
    def _cluster_sheep(self, sheep_locations: List[Dict], cluster_distance: float = 0.1) -> List[List[Dict]]:
        """
        Cluster nearby sheep together.
        
        Args:
            sheep_locations: List of sheep locations
            cluster_distance: Maximum distance for clustering (normalized)
        
        Returns:
            List of sheep groups
        """
        if not sheep_locations:
            return []
        
        groups = []
        unassigned = sheep_locations.copy()
        
        while unassigned:
            # Start new group with first unassigned sheep
            current_group = [unassigned.pop(0)]
            current_pos = np.array(current_group[0]['center_normalized'])
            
            # Find all nearby sheep
            i = 0
            while i < len(unassigned):
                sheep_pos = np.array(unassigned[i]['center_normalized'])
                distance = np.linalg.norm(sheep_pos - current_pos)
                
                if distance < cluster_distance:
                    current_group.append(unassigned.pop(i))
                else:
                    i += 1
            
            groups.append(current_group)
        
        return groups
    
    def generate_simple_command(self, sheep_location: Dict) -> Dict:
        """
        Generate a simple command to move towards a sheep.
        Returns single command (simpler interface).
        
        Args:
            sheep_location: Sheep location dict with 'center_normalized'
        
        Returns:
            Single command dict
        """
        sheep_pos = np.array(sheep_location['center_normalized'])
        robot_pos = self.robot_position
        
        # Calculate direction
        direction = sheep_pos - robot_pos
        distance = np.linalg.norm(direction)
        
        if distance < 0.02:
            return {
                'command': Direction.STOP.value,
                'message': 'At sheep location'
            }
        
        # Calculate angle
        angle = np.degrees(np.arctan2(direction[1], direction[0]))
        if angle < 0:
            angle += 360
        
        angle_diff = angle - self.robot_heading
        if angle_diff > 180:
            angle_diff -= 360
        elif angle_diff < -180:
            angle_diff += 360
        
        # Determine command
        if abs(angle_diff) > 30:
            if angle_diff > 0:
                return {
                    'command': Direction.TURN_RIGHT.value,
                    'angle': abs(angle_diff),
                    'message': f'Turn right {int(abs(angle_diff))}° towards sheep'
                }
            else:
                return {
                    'command': Direction.TURN_LEFT.value,
                    'angle': abs(angle_diff),
                    'message': f'Turn left {int(abs(angle_diff))}° towards sheep'
                }
        else:
            return {
                'command': Direction.FORWARD.value,
                'distance': min(distance, 0.1),
                'message': f'Move forward towards sheep (distance: {distance:.2f})'
            }


if __name__ == "__main__":
    # Example usage
    nav = RobotNavigationSystem(robot_position=(0.5, 0.5), robot_heading=0)
    
    # Example sheep locations
    sheep_locations = [
        {'center_normalized': (0.3, 0.4), 'sheep_id': 1},
        {'center_normalized': (0.7, 0.6), 'sheep_id': 2},
    ]
    
    commands = nav.calculate_path_to_sheep(sheep_locations)
    print("Navigation commands:")
    for cmd in commands[:5]:  # Show first 5
        print(f"  {cmd}")

