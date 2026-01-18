# Setting Up Official Meta SAM3

## Overview
This guide will help you set up the official Meta SAM3 for sheep detection, which provides the best accuracy.

## Prerequisites
- Python 3.8+ (SAM3 recommends 3.12+)
- **CUDA-compatible GPU** (SAM3 requires CUDA - will not work on CPU/macOS)
- PyTorch 2.7+ with CUDA support
- HuggingFace account with access to SAM3 model

⚠️ **Important**: SAM3 requires CUDA and will not work on macOS or CPU-only systems. For macOS users, use the OpenCV detector instead.

## Step 1: Request Access to SAM3 Model

1. Visit: https://huggingface.co/facebook/sam3
2. Request access to the model repository
3. Wait for approval (usually quick)

## Step 2: Authenticate with HuggingFace

```bash
# Install HuggingFace CLI if needed
pip install huggingface_hub

# Login to HuggingFace
hf auth login
# Enter your access token when prompted
```

## Step 3: Install SAM3 Repository

The repository is already cloned in `sam3_repo/`. Install it:

```bash
source .venv/bin/activate
pip install -e sam3_repo/
```

## Step 4: Verify Installation

Test that SAM3 works:

```bash
source .venv/bin/activate
python -m src.sam3_meta
```

## Step 5: Use Meta SAM3 for Video Processing

Enable Meta SAM3 by setting an environment variable:

```bash
source .venv/bin/activate
export USE_META_SAM3=true
python -m src.process_video_local_sam3 \
    --input videos/farm_drone.mp4 \
    --output output/farm_drone_meta_sam3.mp4 \
    --interval 10
```

## Benefits of Official Meta SAM3

✅ **Best Accuracy** - Official implementation with highest quality  
✅ **Text Prompts** - Natural language prompts like "sheep"  
✅ **Open Vocabulary** - Can detect many concepts  
✅ **Official Support** - Maintained by Meta AI Research  

## Troubleshooting

### Authentication Error
If you see authentication errors:
```bash
hf auth login
# Make sure you've requested access at https://huggingface.co/facebook/sam3
```

### Model Download Issues
The model will auto-download on first use. If it fails:
- Check your internet connection
- Verify HuggingFace authentication
- Check available disk space (~3-4 GB needed)

### Performance
- **GPU**: Fast (recommended)
- **CPU**: Slow (~30-60 seconds per frame)
- Use `--interval 10` or higher to process fewer frames

## Comparison

| Method | Speed | Accuracy | Setup |
|--------|-------|----------|-------|
| OpenCV | Fast | Good | Easy |
| Local SAM2.1 | Slow | Good | Easy |
| **Meta SAM3** | **Medium** | **Best** | **Requires auth** |

