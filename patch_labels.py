import os
import torch
import glob

outputs_dir = "outputs/rice"
pt_files = glob.glob(os.path.join(outputs_dir, "*.pt"))

# Mapping based on fix_classes.py: 
# ["Bacterial_Leaf_Blight", "Rice_Blast", "Rice_Healthy", "Sheath_Blight"]
# BB -> 0
# RB -> 1
# IMG (Healthy) -> 2
# sheath (Sheath) -> 3

count = 0
for fpath in pt_files:
    fname = os.path.basename(fpath)
    if "rice_gnn" in fname: continue # Skip model artifacts
    
    new_y = None
    if fname.startswith("BB"):
        new_y = 0
    elif fname.startswith("RB"):
        new_y = 1
    elif fname.startswith("IMG"):
        new_y = 2
    elif "sheath" in fname or "Sheath" in fname: # 'sheath_blight...'
        new_y = 3
    else:
        print(f"Skipping unknown file: {fname}")
        continue

    try:
        data = torch.load(fpath)
        # Handle both Data object and dict
        if isinstance(data, dict):
            current_y = data['y'][0].item() if isinstance(data['y'], torch.Tensor) else data['y']
        else:
            current_y = data.y.item()
            
        if current_y != new_y or data['y'].dim() == 1 and data['y'].shape[0] == 1 and data['x'].shape[0] != 1:
            # print(f"Patching {fname}: {current_y} -> {new_y}")
            # Get number of nodes
            num_nodes = data['x'].shape[0] if isinstance(data, dict) else data.x.shape[0]
            
            new_y_tensor = torch.full((num_nodes,), int(new_y), dtype=torch.long)

            if isinstance(data, dict):
                data['y'] = new_y_tensor
            else:
                data.y = new_y_tensor
            torch.save(data, fpath)
            count += 1
    except Exception as e:
        print(f"Error processing {fname}: {e}")

print(f"Patched {count} files.")
