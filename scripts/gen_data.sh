#!/usr/bin/env bash
# Materialise synthetic datasets to disk as PNGs (optional; training generates
# them in-memory by default). For real datasets see README dataset section.
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PYTHONPATH"
python - << 'PY'
import os, numpy as np
from PIL import Image
from data_generator.synthetic import SyntheticForensicDataset
for task in ["deepfake","stego","crypto"]:
    ds = SyntheticForensicDataset(task, n=64, size=64, seed=0)
    for cls in (0,1):
        os.makedirs(f"datasets/{task}/{cls}", exist_ok=True)
    for i in range(len(ds)):
        x,y = ds[i]
        arr = (x.numpy().transpose(1,2,0)*255).astype(np.uint8)
        Image.fromarray(arr).save(f"datasets/{task}/{y}/{i:04d}.png")
    print("wrote datasets/"+task)
PY
