"""
Robot Dog Interface
===================
Interface for communicating with robot dog.
Handles command sending and status updates.
"""

from typing import Dict, Optional
from enum import Enum


class Command(Enum):
    """Robot movement commands."""
    FORWARD = "forward"
    BACKWARD = "backward"
    LEFT = "left"
    RIGHT = "right"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    STOP = "stop"


class RobotDogInterface:
    """
    Interface for robot dog communication.
    Implement actual robot communication in send_command().
    """
    
    def __init__(self, robot_ip: Optional[str] = None, robot_port: Optional[int] = None):
        """
        Initialize robot interface.
        
        Args:
            robot_ip: Robot IP address (if using network)
            robot_port: Robot port (if using network)
        """
        self.robot_ip = robot_ip
        self.robot_port = robot_port
        self.connected = False
        self.command_history = []
    
    def connect(self) -> bool:
        """
        Connect to robot dog.
        Implement your connection logic here.
        
        Returns:
            True if connected successfully
        """
        # TODO: Implement actual robot connection
        # Examples:
        # - ROS connection
        # - HTTP API connection
        # - Serial/USB connection
        # - MQTT connection
        
        print("🔗 Connecting to robot dog...")
        # Placeholder
        self.connected = True
        print("✅ Connected to robot dog!")
        return True
    
    def disconnect(self):
        """Disconnect from robot dog."""
        if self.connected:
            print("🔌 Disconnecting from robot dog...")
            self.connected = False
    
    def send_command(self, command: Dict) -> bool:
        """
        Send command to robot dog.
        
        Args:
            command: Command dictionary with 'command' key
        
        Returns:
            True if command sent successfully
        """
        if not self.connected:
            print("⚠️  Not connected to robot. Call connect() first.")
            return False
        
        cmd_type = command.get('command', 'stop')
        message = command.get('message', '')
        
        # TODO: Implement actual robot communication
        # Examples:
        # 
        # ROS:
        #   pub = rospy.Publisher('/robot/cmd', String, queue_size=10)
        #   pub.publish(cmd_type)
        #
        # HTTP API:
        #   requests.post(f'http://{self.robot_ip}:{self.robot_port}/cmd', 
        #                 json=command)
        #
        # MQTT:
        #   mqtt_client.publish('robot/commands', json.dumps(command))
        #
        # Serial:
        #   serial.write(f"{cmd_type}\n".encode())
        
        print(f"🤖 Sending command: {cmd_type}")
        if message:
            print(f"   {message}")
        
        # Store in history
        self.command_history.append(command)
        
        # Placeholder - return True for simulation
        return True
    
    def get_status(self) -> Dict:
        """
        Get robot status.
        
        Returns:
            Status dictionary
        """
        # TODO: Implement actual status retrieval
        return {
            'connected': self.connected,
            'position': None,  # Get from robot
            'heading': None,    # Get from robot
            'battery': None,   # Get from robot
            'status': 'ready' if self.connected else 'disconnected'
        }
    
    def emergency_stop(self):
        """Send emergency stop command."""
        self.send_command({
            'command': Command.STOP.value,
            'message': 'Emergency stop',
            'emergency': True
        })


if __name__ == "__main__":
    # Example usage
    robot = RobotDogInterface()
    
    if robot.connect():
        # Send test command
        robot.send_command({
            'command': Command.FORWARD.value,
            'message': 'Move forward',
            'distance': 0.1
        })
        
        robot.disconnect()

