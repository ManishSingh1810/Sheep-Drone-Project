# 📁 Project Structure Overview

## Complete Folder Structure

```
Sheep Drone Project/
│
├── 📹 videos/                          # INPUT: Raw drone videos
│   ├── farm_drone.mp4
│   └── farm_drone2.mp4
│
├── 📂 data/                            # PROCESSED DATA
│   ├── frames_raw/                    # Extracted frames (for detection)
│   │   └── frame_000010.jpg, ...
│   └── frames_labeled/                # Labeled images (from Roboflow)
│       └── (download from Roboflow)
│
├── 🤖 models/                          # MODEL FILES
│   ├── yolov8n.pt                     # YOLO nano
│   ├── yolov8m.pt                     # YOLO medium
│   ├── sam2.1_b.pt                    # SAM base
│   └── sam2.1_l.pt                    # SAM large
│
├── 💻 src/                             # SOURCE CODE (Organized)
│   ├── __init__.py
│   ├── frame_extractor.py             # Extract frames from video
│   ├── inference_roboflow.py          # Roboflow API calls
│   ├── herd_logic.py                  # Herding strategy
│   ├── dog_interface.py              # Robot communication
│   └── main_pipeline.py               # Main orchestration
│
├── 📊 dataset/                         # TRAINING DATA
│   ├── images/                        # Training images
│   └── labels/                        # YOLO format labels
│
└── 🐑 Root Level Files                 # MAIN SCRIPTS
    ├── sheep_detection_system.py       # Detection system
    ├── robot_navigation.py            # Navigation logic
    ├── integration_api.py             # Integration API
    ├── main_pipeline.py               # Full pipeline
    └── ... (other utility scripts)
```

## 📋 Folder Purposes

### `videos/`
- **Purpose**: Store raw drone video files
- **When to use**: Place new drone footage here
- **Contents**: MP4 video files from drone

### `data/frames_raw/`
- **Purpose**: Store extracted frames from videos
- **When to use**: After running `frame_extractor.py`
- **Contents**: Individual JPG images (frames)
- **Usage**: These are sent to Roboflow for detection

### `data/frames_labeled/`
- **Purpose**: Store labeled images from Roboflow
- **When to use**: After downloading from Roboflow
- **Contents**: Images with annotations
- **Usage**: For training custom models

### `models/`
- **Purpose**: Store local model files
- **When to use**: For local inference (not using Roboflow)
- **Contents**: `.pt` model weight files
- **Usage**: Load models for local detection

### `src/` - Source Modules

#### `frame_extractor.py`
- Extracts frames from videos
- Saves to `data/frames_raw/`

#### `inference_roboflow.py`
- Handles Roboflow API calls
- Processes images via workflow

#### `herd_logic.py`
- Clusters sheep into groups
- Plans gathering strategy
- Prioritizes targets

#### `dog_interface.py`
- **TODO**: Implement robot communication
- Sends commands to robot dog
- Gets robot status

#### `main_pipeline.py`
- Orchestrates entire workflow
- Video → Frames → Detection → Planning → Herding

## 🔄 Typical Workflow

```
1. videos/farm_drone2.mp4
   ↓ (frame_extractor.py)
2. data/frames_raw/*.jpg
   ↓ (inference_roboflow.py)
3. Sheep detections
   ↓ (herd_logic.py)
4. Gathering plan
   ↓ (dog_interface.py)
5. Robot commands
   ↓
6. Robot gathers sheep
```

## 🚀 Quick Start

```bash
# 1. Extract frames
python3 src/frame_extractor.py

# 2. Run detection
python3 run_detection.py

# 3. Run full pipeline
python3 -c "from src.main_pipeline import SheepHerdingPipeline; \
            p = SheepHerdingPipeline(api_key, workspace, workflow_id); \
            p.run_full_pipeline('videos/farm_drone2.mp4')"
```

## 📝 Notes

- **`drone_images/`**: Legacy folder (use `data/frames_raw/` instead)
- **`dataset/`**: Training data (keep for reference)
- All model files moved to `models/` folder
- Source code organized in `src/` folder

