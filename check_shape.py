import torch
import os

folder = "outputs/rice"
files = [f for f in os.listdir(folder) if f.endswith(".pt")]
if files:
    path = os.path.join(folder, files[0])
    data = torch.load(path)
    print(f"File: {path}")
    if "x" in data:
        print(f"x shape: {data['x'].shape}")
    else:
        print("No x in data")
else:
    print("No pt files found")
