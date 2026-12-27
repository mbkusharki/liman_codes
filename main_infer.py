import argparse, os, json, torch
from PIL import Image
from tqdm import tqdm
from pathlib import Path

from src.config import load_config
from src.data.dataset import ImageFolderFlat, discover_classes_single_root
from src.data.preprocess import img_to_tensor
from src.graph.build_graph import build_grid_graph_from_features
from src.utils.vis import draw_boxes

def get_images_from_folder(folder_path):
    """Get all image files directly from a folder."""
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    images = []
    for file in Path(folder_path).iterdir():
        if file.is_file() and file.suffix.lower() in valid_extensions:
            images.append(str(file))
    return sorted(images)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--crop", choices=["rice","maize","wheat","all"], default=None,
                    help="Override active_crop in config. Use 'all' to process all crops.")
    ap.add_argument("--disease", type=str, default=None,
                    help="Process specific disease folder only (e.g., 'Bacterial_Leaf_Blight')")
    ap.add_argument("--limit", type=int, default=999999)
    args = ap.parse_args()

    cfg = load_config(args.config)
    chosen_crop = args.crop or getattr(cfg, "active_crop", "all")
    
    crops_to_process = list(cfg.crop_paths.keys()) if chosen_crop == "all" else [chosen_crop]

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # Models
    import torchvision.models as models
    import torch.nn as nn
    cnn = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    cnn.classifier = nn.Identity()
    cnn = cnn.to(device)
    cnn.eval()
    for p in cnn.parameters(): p.requires_grad_(False)

    for current_crop in crops_to_process:
        crop_root = cfg.crop_paths.get(current_crop)
        if not crop_root or not os.path.isdir(crop_root):
            print(f"Warning: Crop folder not found for '{current_crop}' at '{crop_root}'. Skipping.")
            continue
            
        print(f"\n--- Starting processing for crop: {current_crop} ---")

        # Always determine full list of classes for consistent indexing
        all_classes = discover_classes_single_root(crop_root) if getattr(cfg, "auto_discover_classes", True) else cfg.classes
        all_classes.sort() # Ensure consistent order
        
        if args.disease:
            diseases = [args.disease]
        else:
            diseases = all_classes

        for disease_name in diseases:
            disease_path = os.path.join(crop_root, disease_name)
            if not os.path.isdir(disease_path):
                print(f"Warning: Disease folder not found: {disease_path}")
                continue

            print(f"Processing disease: {disease_name}")
            
            # Get images directly from the disease folder
            image_paths = get_images_from_folder(disease_path)
            if not image_paths:
                print(f"Warning: No images found in {disease_path}")
                continue

            # Get correct global index
            try:
                label_idx = all_classes.index(disease_name)
            except ValueError:
                print(f"Warning: {disease_name} not in discovered classes {all_classes}. Skipping.")
                continue

            classes = all_classes # Pass full class list

            # Always save to outputs/{current_crop}/{disease}/
            out_dir = (cfg.outputs_dir or "outputs/{crop}/{disease}").format(crop=current_crop, disease=disease_name)
            os.makedirs(out_dir, exist_ok=True)

            desc = f"Processing {current_crop}/{disease_name}"
            total_images = min(len(image_paths), args.limit)

            for img_path in tqdm(image_paths[:total_images], desc=desc):
                base = os.path.splitext(os.path.basename(img_path))[0]
                pt_path = os.path.join(out_dir, f"{base}.pt")
                if os.path.exists(pt_path):
                    continue
                    
                try:
                    img = Image.open(img_path).convert("RGB")
                    process_single_image(img, img_path, label_idx, cnn, device, out_dir)
                except Exception as e:
                    tqdm.write(f"Skipping corrupted image {img_path}: {e}")

            with open(os.path.join(out_dir, "classes.json"), "w", encoding="utf-8") as f:
                json.dump({"classes": all_classes, "crop": current_crop, "disease": disease_name, "root": crop_root}, f, indent=2)

            print(f"[{current_crop}/{disease_name}] Saved graphs & previews -> {out_dir}")

def process_single_image(img, path, label, cnn, device, out_dir):
    """Process a single image through the pipeline."""
    from torchvision.transforms import functional as TF
    
    # Resize to 224x224 for EfficientNet-B0
    img_resized = TF.resize(img, [224, 224])
    t = img_to_tensor(img_resized).unsqueeze(0).to(device) # [1, 3, 224, 224]

    with torch.no_grad():
        features = cnn.features(t) # [1, 1280, 7, 7]
    
    # Save graph
    graph = build_grid_graph_from_features(features, label)
    
    base = os.path.splitext(os.path.basename(path))[0]
    torch.save(graph, os.path.join(out_dir, f"{base}.pt"))

if __name__ == "__main__":
    main()