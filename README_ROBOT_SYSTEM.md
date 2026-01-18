# 🤖 Robot Dog Sheep Gathering System

Complete system for detecting sheep from drone images and controlling a robot dog to gather them.

## 🎯 System Overview

```
Drone Images → SAM3 Detection → Sheep Locations → Robot Navigation → Gather Sheep → Shelter
```

## 📁 System Components

### 1. **sheep_detection_system.py**
- Processes individual images (not video)
- Uses Roboflow SAM3 workflow
- **Counts unique sheep correctly** (no duplicates!)
- Extracts sheep locations (pixel + normalized coordinates)

### 2. **robot_navigation.py**
- Generates navigation commands for robot dog
- Commands: forward, backward, left, right, turn_left, turn_right, stop
- Path planning to sheep locations
- Clustering nearby sheep

### 3. **integration_api.py**
- Main integration class
- Connects detection with navigation
- Provides simple API for robot communication
- Tracks gathered sheep

### 4. **example_usage.py**
- Complete working example
- Shows how to use the system end-to-end

## 🚀 Quick Start

### Step 1: Prepare Images

Create a folder with drone images:
```bash
mkdir drone_images
# Copy your drone images to this folder
```

### Step 2: Run Detection

```python
from integration_api import RobotDogIntegration

# Initialize (recommended: load from environment variables)
#
# export ROBOFLOW_API_KEY="YOUR_KEY_HERE"
# export ROBOFLOW_WORKSPACE="robotics-r88ik"
# export ROBOFLOW_WORKFLOW_ID="find-sheep-2"
#
from src.config import get_roboflow_config
api_key, workspace_name, workflow_id = get_roboflow_config()

system = RobotDogIntegration(
    api_key=api_key,
    workspace_name=workspace_name,
    workflow_id=workflow_id
)

# Process images
system.process_drone_images("drone_images/")

# Get sheep locations
locations = system.get_sheep_locations()
print(f"Found {locations['total_sheep']} unique sheep!")
```

### Step 3: Get Navigation Commands

```python
# Get next command for robot
command = system.get_next_navigation_command()
print(command)
# Output: {'command': 'forward', 'message': 'Move forward...', ...}

# Send to robot (implement your robot communication)
send_command_to_robot(command)
```

### Step 4: Complete Example

```bash
python3 example_usage.py
```

## 📊 Fixed Counting Issue

**Before:** Counted 3000 sheep (duplicates across frames)  
**After:** Counts unique sheep only (deduplicates across images)

The system now:
- ✅ Tracks sheep across multiple images
- ✅ Uses spatial clustering to identify same sheep
- ✅ Reports **actual unique count**, not total detections

## 🎮 Robot Commands

The system generates these commands:

| Command | Description |
|---------|-------------|
| `forward` | Move forward |
| `backward` | Move backward |
| `left` | Move left |
| `right` | Move right |
| `turn_left` | Turn left (degrees) |
| `turn_right` | Turn right (degrees) |
| `stop` | Stop movement |

## 🔌 Integration with Your Robot

Edit `integration_api.py` → `send_command_to_robot()` function:

```python
def send_command_to_robot(command: Dict) -> bool:
    """Send command to your robot."""
    
    # Example: ROS topic
    # rospy.Publisher('/robot/cmd', String).publish(command['command'])
    
    # Example: HTTP API
    # requests.post('http://robot-ip:8080/command', json=command)
    
    # Example: MQTT
    # mqtt_client.publish('robot/commands', json.dumps(command))
    
    return True
```

## 📍 Coordinate System

- **Normalized coordinates**: 0.0 to 1.0 (relative to image)
  - (0.0, 0.0) = Top-left corner
  - (1.0, 1.0) = Bottom-right corner
  - (0.5, 0.5) = Center

- **Pixel coordinates**: Actual pixel positions in image

## 🎯 Workflow

1. **Process Images**: `system.process_drone_images("folder/")`
2. **Get Locations**: `system.get_sheep_locations()`
3. **Get Commands**: `system.get_next_navigation_command()`
4. **Send to Robot**: `send_command_to_robot(command)`
5. **Mark Gathered**: `system.mark_sheep_gathered(sheep_id)`
6. **Repeat** until all sheep gathered
7. **Navigate to Shelter**: `system.navigate_to_shelter()`

## 📝 Example Output

```
✅ Processed 10 images
📊 Total unique sheep detected: 45
📝 Raw detections: 120 (across all images)
🏷️  Actual unique sheep: 45

Command: forward
Message: Move forward towards sheep (distance: 0.15)
Target: Sheep #12 at (0.3, 0.4)
```

## 🔧 Configuration

### Set Robot Starting Position
```python
system = RobotDogIntegration(
    ...,
    robot_start_position=(0.5, 0.5),  # Center
    robot_start_heading=0.0  # Facing right
)
```

### Set Shelter Location
```python
system.set_shelter_position((0.9, 0.9))  # Bottom-right
```

## 🎯 Next Steps

1. **Add your images** to `drone_images/` folder
2. **Run detection**: Process images to find sheep
3. **Integrate robot**: Connect `send_command_to_robot()` to your robot
4. **Test**: Run example and verify commands
5. **Deploy**: Use in production!

## 📚 API Reference

### `RobotDogIntegration`

- `process_drone_images(folder)` - Process all images
- `get_sheep_locations()` - Get all sheep positions
- `get_next_navigation_command()` - Get next robot command
- `mark_sheep_gathered(sheep_id)` - Mark sheep as gathered
- `navigate_to_shelter()` - Get commands to shelter
- `get_system_status()` - Get current status

## ✅ Features

- ✅ Image-based processing (not video)
- ✅ Unique sheep counting (no duplicates)
- ✅ Location extraction
- ✅ Navigation command generation
- ✅ Path planning
- ✅ Robot integration ready
- ✅ Status tracking

