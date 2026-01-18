"""
Configuration Module
===================
Centralized configuration for Roboflow integration.
Loads settings from environment variables where appropriate.
"""

import os


# Roboflow API Configuration
ROBOFLOW_API_URL = "https://serverless.roboflow.com"
ROBOFLOW_WORKSPACE = os.environ.get("ROBOFLOW_WORKSPACE", "robotics-r88ik")
ROBOFLOW_WORKFLOW_ID = os.environ.get("ROBOFLOW_WORKFLOW_ID", "find-sheep-2")

# API Key - Load from environment variable
def get_roboflow_api_key() -> str:
    """
    Get Roboflow API key from environment variable.
    
    Returns:
        API key string
        
    Raises:
        ValueError: If ROBOFLOW_API_KEY environment variable is not set
    """
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    
    if not api_key:
        raise ValueError(
            "ROBOFLOW_API_KEY environment variable is not set.\n"
            "Please set it using: export ROBOFLOW_API_KEY='your_api_key'\n"
            "Or add it to your .env file and load it with python-dotenv."
        )
    
    return api_key


def get_roboflow_config() -> tuple[str, str, str]:
    """
    Return (api_key, workspace, workflow_id) using env vars + safe defaults.
    """
    return (get_roboflow_api_key(), ROBOFLOW_WORKSPACE, ROBOFLOW_WORKFLOW_ID)


if __name__ == "__main__":
    """Test configuration loading."""
    print("🔧 Roboflow Configuration")
    print("=" * 60)
    print(f"API URL: {ROBOFLOW_API_URL}")
    print(f"Workspace: {ROBOFLOW_WORKSPACE}")
    print(f"Workflow ID: {ROBOFLOW_WORKFLOW_ID}")
    
    try:
        api_key = get_roboflow_api_key()
        # Show only first and last 4 characters for security
        masked_key = f"{api_key[:4]}...{api_key[-4:]}" if len(api_key) > 8 else "***"
        print(f"API Key: {masked_key} ✅")
    except ValueError as e:
        print(f"API Key: ❌ {e}")

