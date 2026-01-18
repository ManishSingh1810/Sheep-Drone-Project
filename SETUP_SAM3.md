# Setting Up Local SAM3 Detection

## Overview
This guide will help you set up local SAM3 (Segment Anything Model 3) for sheep detection, replacing the Roboflow API calls with local processing.

## Prerequisites
- Python 3.8+
- Ultralytics >= 8.3.237 (already installed)
- ~2-3 GB free disk space for the model

## Step 1: Download SAM3 Model

You need to download the `sam3.pt` model file. Choose one method:

### Method 1: Automatic Download (if SSL works)
```bash
python download_sam3_model.py
```

### Method 2: Manual Download
1. Visit: https://github.com/ultralytics/assets/releases/download/v8.3.0/sam3.pt
2. Download the `sam3.pt` file
3. Save it to: `models/sam3.pt`

### Method 3: Using wget or curl
```bash
mkdir -p models
cd models
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/sam3.pt
# OR
curl -L -o sam3.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/sam3.pt
```

## Step 2: Verify Installation

Test that SAM3 is working:
```bash
source .venv/bin/activate
python -m src.sam3_local
```

This will test detection on a sample frame.

## Step 3: Process Video with Local SAM3

Once the model is downloaded, you can process videos locally:

```bash
source .venv/bin/activate
python -m src.process_video_local_sam3 \
    --input videos/farm_drone.mp4 \
    --output output/farm_drone_sam3_commands.mp4 \
    --interval 5
```

## Benefits of Local SAM3

✅ **No API calls** - Works completely offline  
✅ **Faster processing** - No network latency  
✅ **No API costs** - Free to use  
✅ **Privacy** - Images never leave your computer  
✅ **Consistent results** - Same model every time  

## Troubleshooting

### Model not found
- Ensure `models/sam3.pt` exists
- Check file size (should be ~2-3 GB)
- Verify the path in the command

### Import errors
- Make sure Ultralytics is up to date: `pip install -U ultralytics>=8.3.237`
- Check Python version: `python --version` (needs 3.8+)

### Slow performance
- Use `--interval` to process fewer frames (e.g., `--interval 10`)
- Consider using a GPU if available
- SAM3 is slower than API calls but more accurate

## Comparison: API vs Local

| Feature | Roboflow API | Local SAM3 |
|---------|--------------|------------|
| Speed | Fast (network) | Slower (local processing) |
| Accuracy | High | High |
| Cost | API credits | Free |
| Offline | No | Yes |
| Setup | Easy | Requires model download |

