# 🐑 Drone Sheep Herding System

Complete system for detecting sheep from drone footage and controlling a robot dog to gather them.

## 📁 Project Structure

```
Sheep Drone Project/
│
├── 📹 videos/                    # Raw drone videos
│   ├── farm_drone.mp4
│   └── farm_drone2.mp4
│
├── 📂 data/                      # Processed data
│   ├── frames_raw/              # Frames extracted from videos (for processing)
│   └── frames_labeled/           # Labeled images from Roboflow (after training)
│
├── 🤖 models/                    # Local model files
│   ├── yolov8n.pt               # YOLO nano model
│   ├── yolov8m.pt               # YOLO medium model
│   ├── sam2.1_b.pt              # SAM base model
│   └── sam2.1_l.pt              # SAM large model
│
├── 💻 src/                       # Source code modules (NEW - Organized)
│   ├── __init__.py
│   ├── frame_extractor.py       # Extract frames from videos
│   ├── inference_roboflow.py    # Roboflow API inference
│   ├── herd_logic.py            # Herding strategy and path planning
│   ├── dog_interface.py         # Robot dog communication interface
│   └── main_pipeline.py         # Main orchestration pipeline
│
├── 📊 dataset/                   # Training dataset (images + labels)
│   ├── images/
│   └── labels/
│
├── 🐑 Core Detection Files
│   ├── sheep_detection_system.py      # Detection system (uses Roboflow)
│   ├── robot_navigation.py            # Navigation command generation
│   ├── integration_api.py             # Integration API for robot
│   ├── roboflow_workflow_detection.py # Video detection (Roboflow)
│   ├── sam_only_detection.py          # SAM-only detection
│   ├── sam3_detection.py              # SAM3 detection (hybrid)
│   └── main.py                         # OpenCV-based detection
│
├── 🛠️ Utilities
│   ├── extract_images_from_video.py   # Utility: video → images
│   ├── auto_label_sam.py              # Auto-labeling tool
│   ├── upload_to_roboflow.py          # Upload dataset to Roboflow
│   ├── example_usage.py               # Example usage
│   ├── run_detection.py               # Quick test script
│   └── show_results.py                 # Display results
│
└── 📄 Documentation
    ├── requirements.txt                # Python dependencies
    ├── README.md                       # This file
    ├── README_ROBOT_SYSTEM.md          # Robot system documentation
    └── PERFORMANCE_NOTES.md            # Performance optimization notes
```

## 📂 Folder Descriptions

### `videos/`
**Purpose**: Store raw drone video files  
**Contents**: 
- Original drone footage (MP4 files)
- Input videos for processing

**Usage**: Place your drone videos here before processing.

---

### `data/frames_raw/`
**Purpose**: Store frames extracted from videos  
**Contents**:
- Individual frame images (JPG/PNG)
- Extracted for processing and detection

**Usage**: 
- Created by `frame_extractor.py` or `extract_images_from_video.py`
- These frames are sent to Roboflow for detection

---

### `data/frames_labeled/`
**Purpose**: Store labeled images from Roboflow  
**Contents**:
- Images with annotations/labels
- Used for training custom models

**Usage**: 
- Download labeled images from Roboflow after annotation
- Use for training YOLO or other models

---

### `models/`
**Purpose**: Store local model files  
**Contents**:
- YOLO model weights (`.pt` files)
- SAM model files
- Custom trained models

**Usage**: 
- Download models here for local inference
- Store trained models after training

---

### `src/` - Source Code Modules

#### `frame_extractor.py`
**Purpose**: Extract frames from videos  
**Function**: `extract_frames(video_path, output_dir, frame_interval)`

**Usage**:
```python
from src.frame_extractor import extract_frames
extract_frames("videos/farm_drone2.mp4", "data/frames_raw", frame_interval=10)
```

---

#### `inference_roboflow.py`
**Purpose**: Run Roboflow workflow inference on images  
**Class**: `RoboflowInference`

**Usage**:
```python
from src.inference_roboflow import RoboflowInference

inferencer = RoboflowInference(api_key, workspace, workflow_id)
result = inferencer.infer_image("data/frames_raw/frame_000010.jpg")
```

---

#### `herd_logic.py`
**Purpose**: Core herding logic and path planning  
**Class**: `HerdLogic`

**Features**:
- Clusters nearby sheep into groups
- Prioritizes gathering targets
- Plans optimal gathering path

**Usage**:
```python
from src.herd_logic import HerdLogic

logic = HerdLogic()
path = logic.plan_gathering_path(sheep_locations, robot_position)
```

---

#### `dog_interface.py`
**Purpose**: Interface for robot dog communication  
**Class**: `RobotDogInterface`

**Features**:
- Send commands to robot (forward, backward, turn, etc.)
- Get robot status
- Emergency stop

**Usage**:
```python
from src.dog_interface import RobotDogInterface

robot = RobotDogInterface(robot_ip="192.168.1.100")
robot.connect()
robot.send_command({'command': 'forward', 'distance': 0.1})
```

**TODO**: Implement actual robot communication in `send_command()` method.

---

#### `main_pipeline.py`
**Purpose**: Main orchestration pipeline  
**Class**: `SheepHerdingPipeline`

**Features**:
- Orchestrates entire workflow
- Video → Frames → Detection → Planning → Herding

**Usage**:
```python
from src.main_pipeline import SheepHerdingPipeline

pipeline = SheepHerdingPipeline(api_key, workspace, workflow_id)
pipeline.run_full_pipeline("videos/farm_drone2.mp4", auto_execute=False)
```

---

## 🚀 Quick Start

### 1. Extract Frames from Video
```bash
python3 src/frame_extractor.py
# Or use the utility:
python3 extract_images_from_video.py
```

### 2. Process Images and Detect Sheep
```python
from integration_api import RobotDogIntegration

system = RobotDogIntegration(api_key, workspace, workflow_id)
system.process_drone_images("data/frames_raw/")
```

### 3. Run Full Pipeline
```python
from src.main_pipeline import SheepHerdingPipeline

pipeline = SheepHerdingPipeline(api_key, workspace, workflow_id)
pipeline.run_full_pipeline("videos/farm_drone2.mp4")
```

---

## 🔧 Configuration

### Roboflow Credentials (recommended: environment variables)
Set these in your shell (or in a local `.env` file that you do **not** commit):

```bash
export ROBOFLOW_API_KEY="YOUR_KEY_HERE"
export ROBOFLOW_WORKSPACE="robotics-r88ik"
export ROBOFLOW_WORKFLOW_ID="find-sheep-2"
```

This repo includes `env.example` you can copy locally.

### Robot Configuration
Edit `src/dog_interface.py`:
```python
robot = RobotDogInterface(robot_ip="YOUR_ROBOT_IP", robot_port=8080)
```

---

## 📊 Workflow

```
1. videos/farm_drone2.mp4
   ↓
2. src/frame_extractor.py
   ↓
3. data/frames_raw/ (extracted frames)
   ↓
4. src/inference_roboflow.py (detection)
   ↓
5. src/herd_logic.py (planning)
   ↓
6. src/dog_interface.py (robot commands)
   ↓
7. Robot dog gathers sheep
```

---

## 📝 Key Files

| File | Purpose |
|------|---------|
| `src/main_pipeline.py` | **Main entry point** - Run full pipeline |
| `src/frame_extractor.py` | Extract frames from video |
| `src/inference_roboflow.py` | Roboflow API inference |
| `src/herd_logic.py` | Herding strategy |
| `src/dog_interface.py` | Robot communication |
| `integration_api.py` | High-level integration API |
| `sheep_detection_system.py` | Detection system |
| `robot_navigation.py` | Navigation commands |

---

## 🎯 Usage Examples

### Extract and Process
```bash
# Extract frames
python3 src/frame_extractor.py

# Process images
python3 run_detection.py
```

### Full Pipeline
```python
from src.main_pipeline import SheepHerdingPipeline

pipeline = SheepHerdingPipeline(api_key, workspace, workflow_id)
pipeline.run_full_pipeline("videos/farm_drone2.mp4", auto_execute=False)
```

---

## 📚 Additional Documentation

- `README_ROBOT_SYSTEM.md` - Robot integration details
- `PERFORMANCE_NOTES.md` - Performance optimizations
- `ROBOFLOW_GUIDE.md` - Roboflow workflow guide

---

## ✅ Features

- ✅ Image-based processing (not video)
- ✅ Unique sheep counting (no duplicates)
- ✅ Location extraction
- ✅ Path planning
- ✅ Robot command generation
- ✅ Modular architecture
- ✅ Ready for integration

---

## 🔌 Integration

To connect your robot dog, edit `src/dog_interface.py` and implement:
- `connect()` - Connect to robot
- `send_command()` - Send movement commands
- `get_status()` - Get robot status

See the file for examples (ROS, HTTP, MQTT, Serial).
