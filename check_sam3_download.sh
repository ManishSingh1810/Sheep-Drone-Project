#!/bin/bash
# Quick script to check SAM3 download status

MODEL_PATH="models/sam3.pt"

if [ -f "$MODEL_PATH" ]; then
    size=$(du -h "$MODEL_PATH" | cut -f1)
    bytes=$(stat -f%z "$MODEL_PATH" 2>/dev/null || stat -c%s "$MODEL_PATH" 2>/dev/null)
    
    echo "✅ SAM3 model file exists"
    echo "   Location: $MODEL_PATH"
    echo "   Size: $size"
    
    # Check if download is complete (should be ~2-3 GB)
    if [ "$bytes" -gt 2000000000 ]; then
        echo "   Status: ✅ Complete (ready to use)"
    elif [ "$bytes" -gt 1000000 ]; then
        echo "   Status: ⏳ Download in progress..."
        echo "   Progress: $(echo "scale=1; $bytes/1073741824" | bc) GB / ~2.5 GB"
    else
        echo "   Status: ⚠️  File too small, may be incomplete"
    fi
else
    echo "❌ SAM3 model not found: $MODEL_PATH"
    echo ""
    echo "To download, run:"
    echo "  cd models"
    echo "  curl -L -o sam3.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/sam3.pt"
fi

