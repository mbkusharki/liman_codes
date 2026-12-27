import os
import torch
import glob

outputs_dir = "outputs/rice"
pt_files = glob.glob(os.path.join(outputs_dir, "*.pt"))
removed_count = 0

print(f"Checking {len(pt_files)} files...")

for fpath in pt_files:
    if "rice_gnn_gat.pt" in fpath: continue # Skip model checkpoints
    try:
        data = torch.load(fpath)
        if 'x' not in data:
            print(f"Removing {fpath} (missing 'x')")
            os.remove(fpath)
            removed_count += 1
        elif isinstance(data, dict) and data['x'].shape[0] == 0:
             print(f"Removing {fpath} (empty graph)")
             os.remove(fpath)
             removed_count += 1
        elif not isinstance(data, dict) and data.x.shape[0] == 0:
             print(f"Removing {fpath} (empty graph)")
             os.remove(fpath)
             removed_count += 1
        elif (isinstance(data, dict) and data['x'].shape[1] != 5) or (not isinstance(data, dict) and data.x.shape[1] != 5): 
            print(f"Removing {fpath} (wrong shape)")
            os.remove(fpath)
            removed_count += 1
    except Exception as e:
        print(f"Removing {fpath} (load error: {e})")
        os.remove(fpath)
        removed_count += 1

print(f"Done. Removed {removed_count} corrupted files.")
