# 🐑 Roboflow Workflow Detection Guide

## Overview

This uses your Roboflow workflow that already successfully detected sheep in your video. It's the **best solution** because:

✅ **Already tested** - Works on your specific video  
✅ **Uses SAM3** - Roboflow's cloud-based SAM3 model  
✅ **No local models** - Runs on Roboflow servers  
✅ **Accurate** - Already proven to work  

## Quick Start

### 1. Run the Detection

```bash
python3 roboflow_workflow_detection.py
```

That's it! The script is already configured with your credentials.

## How It Works

```
1. Extract frame from video
   ↓
2. Send frame to Roboflow API
   ↓
3. Roboflow workflow processes with SAM3
   ↓
4. Get detection results back
   ↓
5. Draw boxes/masks on video
   ↓
6. Save annotated output
```

## Configuration

Edit `roboflow_workflow_detection.py` to adjust:

```bash
# Recommended: set credentials via environment variables
export ROBOFLOW_API_KEY="YOUR_KEY_HERE"
export ROBOFLOW_WORKSPACE="robotics-r88ik"
export ROBOFLOW_WORKFLOW_ID="find-sheep-2"

# Video path
VIDEO_PATH = "videos/farm_drone2.mp4"

# Processing options
frame_interval=5,  # Process every 5th frame (1 = every frame, slower)
show_masks=False,  # Set True to show masks if workflow provides them
```

## Speed vs Accuracy

| Setting | Speed | Accuracy | Use Case |
|---------|-------|----------|----------|
| `frame_interval=1` | Slow | Best | Every frame processed |
| `frame_interval=5` | Medium | Good | Balanced (default) |
| `frame_interval=10` | Fast | Good | Quick processing |

## Features

- ✅ **Cloud Processing** - No local GPU needed
- ✅ **Real-time Preview** - See results as they process
- ✅ **Progress Tracking** - Shows ETA and progress
- ✅ **Object Tracking** - Maintains IDs across frames
- ✅ **Error Handling** - Gracefully handles API errors
- ✅ **Mask Support** - Shows masks if workflow provides them

## Performance

- **Processing Time**: ~1-3 seconds per frame (depends on internet)
- **Total Time**: For 300 frames @ interval=5: ~60-90 frames = 2-5 minutes
- **Internet Required**: Yes (cloud processing)

## Troubleshooting

### "Connection Error"
- Check your internet connection
- Verify API key is correct

### "Workflow Not Found"
- Verify workspace name and workflow ID
- Check Roboflow dashboard

### "Too Slow"
- Increase `frame_interval` (e.g., 10 instead of 5)
- Check internet speed

### "Rate Limit Error"
- Roboflow may have API rate limits
- Reduce `frame_interval` or wait between runs

## Output

The script creates:
- **Annotated video**: `output_roboflow_workflow.mp4`
- **Real-time preview**: Shows detections as they're found
- **Statistics**: Total sheep, max per frame, unique tracks

## Advantages Over Local Methods

| Feature | Roboflow Workflow | Local SAM |
|---------|------------------|-----------|
| **Setup** | ✅ Already done | ❌ Need to download models |
| **Accuracy** | ✅ Proven on your video | ⚠️ May need tuning |
| **Speed** | ⚠️ Depends on internet | ✅ Local processing |
| **Cost** | ⚠️ May have API limits | ✅ Free |
| **GPU Needed** | ✅ No | ❌ Yes (for speed) |

## Next Steps

1. **Run the script** and see results
2. **Adjust `frame_interval`** for speed/accuracy balance
3. **Check output video** for quality
4. **Compare with local methods** if needed**

