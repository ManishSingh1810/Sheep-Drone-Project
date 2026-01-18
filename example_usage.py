"""
Example Usage of Robot Dog Sheep Gathering System
=================================================
Complete example showing how to use the system.
"""

from integration_api import RobotDogIntegration, send_command_to_robot
import os
from src.config import get_roboflow_config


def main():
    """Main example function."""
    
    # Configuration
    API_KEY, WORKSPACE_NAME, WORKFLOW_ID = get_roboflow_config()
    
    print("🤖 Robot Dog Sheep Gathering System")
    print("=" * 60)
    
    # Step 1: Initialize system
    print("\n1️⃣ Initializing system...")
    system = RobotDogIntegration(
        api_key=API_KEY,
        workspace_name=WORKSPACE_NAME,
        workflow_id=WORKFLOW_ID,
        robot_start_position=(0.5, 0.5),  # Center of field
        robot_start_heading=0.0  # Facing right
    )
    print("✅ System initialized!")
    
    # Step 2: Process drone images
    print("\n2️⃣ Processing drone images...")
    image_folder = "drone_images"  # Change to your image folder
    
    if os.path.exists(image_folder):
        result = system.process_drone_images(image_folder)
        
        if 'error' not in result:
            print(f"✅ Processed {result['processed_images']} images")
            print(f"📊 Total unique sheep detected: {result['total_unique_sheep']}")
            print(f"📝 Raw detections: {result['total_raw_detections']}")
        else:
            print(f"❌ Error: {result['error']}")
    else:
        print(f"⚠️  Image folder '{image_folder}' not found")
        print("   Creating example structure...")
        os.makedirs(image_folder, exist_ok=True)
        print(f"   Please add your drone images to: {image_folder}/")
        return
    
    # Step 3: Get sheep locations
    print("\n3️⃣ Getting sheep locations...")
    locations = system.get_sheep_locations()
    print(f"✅ Found {locations['total_sheep']} unique sheep")
    
    # Step 4: Get system status
    print("\n4️⃣ System status:")
    status = system.get_system_status()
    print(f"   Total sheep: {status['total_sheep_detected']}")
    print(f"   Gathered: {status['sheep_gathered']}")
    print(f"   Remaining: {status['sheep_remaining']}")
    print(f"   Robot position: {status['robot_position']}")
    
    # Step 5: Generate navigation commands
    print("\n5️⃣ Generating navigation commands...")
    
    # Gather all sheep one by one
    max_iterations = 100  # Safety limit
    iteration = 0
    
    while status['sheep_remaining'] > 0 and iteration < max_iterations:
        iteration += 1
        
        # Get next command
        command = system.get_next_navigation_command()
        
        print(f"\n   Command #{iteration}: {command['command']}")
        print(f"   {command.get('message', '')}")
        
        if command['status'] == 'complete':
            print("   ✅ All sheep gathered!")
            break
        
        if command['status'] == 'error':
            print(f"   ⚠️  {command.get('message', 'Error')}")
            break
        
        # Send command to robot (placeholder)
        success = send_command_to_robot(command)
        
        if success and command['command'] == 'stop':
            # Robot reached sheep - mark as gathered
            if 'target_sheep_id' in command:
                system.mark_sheep_gathered(command['target_sheep_id'])
                print(f"   ✅ Sheep {command['target_sheep_id']} gathered!")
        
        # Update status
        status = system.get_system_status()
        
        # Small delay for simulation
        import time
        time.sleep(0.1)
    
    # Step 6: Navigate to shelter
    print("\n6️⃣ Navigating to shelter...")
    shelter_commands = system.navigate_to_shelter()
    print(f"   Generated {len(shelter_commands)} commands to reach shelter")
    
    print("\n" + "=" * 60)
    print("✅ Example complete!")
    print("\nNext steps:")
    print("1. Add your drone images to 'drone_images/' folder")
    print("2. Run this script to process images")
    print("3. Integrate send_command_to_robot() with your actual robot")
    print("4. Set shelter position if different from default")


if __name__ == "__main__":
    main()

