"""
Quick run script to test the detection system
"""
from integration_api import RobotDogIntegration
import os
from src.config import get_roboflow_config

# Configuration
API_KEY, WORKSPACE_NAME, WORKFLOW_ID = get_roboflow_config()

print("🤖 Robot Dog Sheep Gathering System - Test Run")
print("=" * 60)

# Initialize system
print("\n1️⃣ Initializing system...")
system = RobotDogIntegration(
    api_key=API_KEY,
    workspace_name=WORKSPACE_NAME,
    workflow_id=WORKFLOW_ID,
    robot_start_position=(0.5, 0.5),
    robot_start_heading=0.0
)
print("✅ System initialized!")

# Process images
print("\n2️⃣ Processing drone images...")
image_folder = "drone_images"

if os.path.exists(image_folder):
    result = system.process_drone_images(image_folder)
    
    if 'error' not in result:
        print(f"\n✅ Processing Results:")
        print(f"   Images processed: {result['processed_images']}")
        print(f"   Total raw detections: {result['total_raw_detections']}")
        print(f"   🐑 UNIQUE SHEEP COUNT: {result['total_unique_sheep']}")
        print(f"\n   📝 Note: {result['total_unique_sheep']} is the actual count")
        print(f"          (not {result['total_raw_detections']} which includes duplicates)")
    else:
        print(f"❌ Error: {result['error']}")
else:
    print(f"❌ Image folder '{image_folder}' not found")

# Get sheep locations
print("\n3️⃣ Getting sheep locations...")
locations = system.get_sheep_locations()
print(f"✅ Found {locations['total_sheep']} unique sheep")
print(f"\n   First 5 sheep locations:")
for i, sheep in enumerate(locations['sheep_positions'][:5], 1):
    print(f"   {i}. Sheep #{sheep['sheep_id']} at {sheep['center_normalized']} (confidence: {sheep['confidence']:.0%})")

# Get system status
print("\n4️⃣ System Status:")
status = system.get_system_status()
print(f"   Total sheep detected: {status['total_sheep_detected']}")
print(f"   Sheep gathered: {status['sheep_gathered']}")
print(f"   Sheep remaining: {status['sheep_remaining']}")
print(f"   Robot position: {status['robot_position']}")
print(f"   Robot heading: {status['robot_heading']}°")

# Show navigation commands
print("\n5️⃣ Sample Navigation Commands:")
print("   (First 3 commands to gather sheep)")
for i in range(3):
    command = system.get_next_navigation_command()
    if command['status'] == 'complete':
        print("   ✅ All sheep gathered!")
        break
    print(f"   Command {i+1}: {command['command']}")
    print(f"      {command.get('message', '')}")
    if 'target_sheep_id' in command:
        print(f"      Target: Sheep #{command['target_sheep_id']}")

print("\n" + "=" * 60)
print("✅ Test complete!")
print("\nNext: Integrate with your robot dog!")

