import torch
import os
import glob
from collections import Counter

output_dir = "outputs/rice"
pt_files = glob.glob(os.path.join(output_dir, "*.pt"))

labels = []
for f in pt_files:
    if "gnn" in f: continue # Skip model files
    try:
        data = torch.load(f)
        if "y" in data and data["y"].numel() > 0:
            labels.append(data["y"][0].item())
        else:
             print(f"Skipping {f} (empty or no label)")
    except Exception as e:
        print(f"Error reading {f}: {e}")
        try:
             print(f"Type of data in {f}: {type(torch.load(f))}")
        except: pass

counts = Counter(labels)
print("Class distribution:")
for k, v in sorted(counts.items()):
    print(f"  Class ID {k}: {v} samples")

# Load classes.json to map IDs to names
import json
try:
    with open(os.path.join(output_dir, "classes.json"), "r") as f:
        meta = json.load(f)
        print("Class mapping:", meta["classes"])
except:
    print("classes.json not found")
