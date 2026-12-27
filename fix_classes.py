import json
import os

outputs_dir = "outputs/rice"
classes = ["Bacterial_Leaf_Blight", "Rice_Blast", "Rice_Healthy", "Sheath_Blight"]

data = {
    "classes": classes,
    "crop": "rice",
    "root": "datasets/raw/rice"
}

with open(os.path.join(outputs_dir, "classes.json"), "w") as f:
    json.dump(data, f, indent=2)

print(f"Created classes.json in {outputs_dir} with classes: {classes}")
