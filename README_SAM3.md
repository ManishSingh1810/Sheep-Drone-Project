# Local SAM Detection Setup

## ✅ Status: SAM2.1 Working, SAM3 Requires Special Access

**Current Setup:**
- ✅ **SAM2.1** is working and ready to use
- ⚠️ **SAM3** requires special access (gated repository) and is not publicly available

## What's Available

### SAM2.1 (Currently Working)
- **Model files:** `models/sam2.1_b.pt` (base, ~150MB) and `models/sam2.1_l.pt` (large, ~420MB)
- **Status:** ✅ Ready to use
- **Performance:** Accurate detection, but slower than API (~60-70 seconds per image on CPU)

### SAM3 (Requires Special Access)
- **Status:** ⚠️ Not publicly available
- **Issue:** SAM3 model requires authentication to access (gated repository)
- **Alternative:** SAM2.1 provides excellent results and is readily available

## Usage

### Process Video with Local SAM2.1

```bash
source .venv/bin/activate
python -m src.process_video_local_sam3 \
    --input videos/farm_drone.mp4 \
    --output output/farm_drone_sam2_local.mp4 \
    --model models/sam2.1_b.pt \
    --interval 10
```

### Test Detection

```bash
source .venv/bin/activate
python -m src.sam3_local
```

## Model Options

The `--model` parameter accepts:
- `models/sam2.1_b.pt` - Base model (faster, ~150MB)
- `models/sam2.1_l.pt` - Large model (more accurate, ~420MB)
- `sam2.1_b.pt` - Let Ultralytics auto-download
- `sam2.1_l.pt` - Let Ultralytics auto-download

## Performance Notes

- **CPU Processing:** ~60-70 seconds per image (use `--interval` to process fewer frames)
- **GPU Processing:** Much faster if available
- **Recommendation:** Use `--interval 10` or higher to process every 10th frame

## Comparison

| Method | Speed | Accuracy | Cost | Offline |
|--------|-------|----------|------|---------|
| Roboflow API | Fast | High | API credits | No |
| Local SAM2.1 | Slow | High | Free | Yes |
| Local SAM3 | N/A | N/A | N/A | N/A (not available) |

## Summary

✅ **Local SAM detection is working with SAM2.1!**

The system automatically uses SAM2.1 (which is excellent for sheep detection) since SAM3 requires special access that isn't publicly available. SAM2.1 provides high-quality segmentation results.
