import argparse, os, json, torch
from PIL import Image
from tqdm import tqdm
from pathlib import Path

from src.config import load_config
from src.data.dataset import discover_classes_single_root
from src.data.preprocess import img_to_tensor
from src.ensemble.fusion import fuse_detections, box_iou
from src.utils.vis import draw_boxes

import torchvision.models as models
import torch.nn as nn
from src.models.detectors import load_faster_rcnn, load_mask_rcnn, load_retinanet
from torchvision.transforms import functional as TF

def get_images_from_folder(folder_path):
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    images = []
    for file in Path(folder_path).iterdir():
        if file.is_file() and file.suffix.lower() in valid_extensions:
            images.append(str(file))
    return sorted(images)

def process_single_image_ensemble(img, path, label_idx, models_dict, device, out_dir, cfg):
    t = img_to_tensor(img).to(device)
    
    with torch.no_grad(), torch.autocast(device_type=device.type):
        # Get detections
        pred_f = models_dict["frcnn"]([t])[0]
        pred_m = models_dict["mrcnn"]([t])[0]
        pred_r = models_dict["retina"]([t])[0]
    
    # Fuse
    iou_t = cfg.fusion.get("iou_thresh", 0.5) if hasattr(cfg, "fusion") else 0.5
    min_v = cfg.fusion.get("min_votes", 2) if hasattr(cfg, "fusion") else 2
    fused = fuse_detections(pred_f, pred_m, pred_r, iou_thresh=iou_t, min_votes=min_v)
    
    boxes = fused["boxes"].cpu()
    scores = fused["scores"].cpu()
    
    if len(boxes) == 0:
        # Fallback to whole image if no bounding box found
        boxes = torch.tensor([[0, 0, img.width, img.height]], dtype=torch.float)
        scores = torch.tensor([1.0], dtype=torch.float)
    
    # Extract EfficientNet features for each box
    cnn = models_dict["cnn"]
    node_features = []
    
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img.width, x2), min(img.height, y2)
        
        if x2 <= x1 or y2 <= y1:
            crop = img.resize((224, 224))
        else:
            crop = img.crop((x1, y1, x2, y2)).resize((224, 224))
            
        crop_t = img_to_tensor(crop).unsqueeze(0).to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type):
            feat = cnn(crop_t) # [1, 1280]
        node_features.append(feat.cpu().squeeze(0))
        
    x = torch.stack(node_features) # [N, 1280]
    y = torch.tensor([label_idx], dtype=torch.long)
    
    # Build edges based on IoU threshold
    iou_thresh_edge = cfg.graph.get("iou_edge_thresh", 0.3) if hasattr(cfg, "graph") else 0.3
    ious = box_iou(boxes, boxes)
    ei_src, ei_dst = [], []
    N = len(boxes)
    for i in range(N):
        for j in range(N):
            if i != j and ious[i, j] >= iou_thresh_edge:
                ei_src.append(i)
                ei_dst.append(j)
                
    if not ei_src and N > 1: # Fallback: fully connected if no overlap
        for i in range(N):
            for j in range(N):
                if i != j:
                    ei_src.append(i)
                    ei_dst.append(j)
                    
    edge_index = torch.tensor([ei_src, ei_dst], dtype=torch.long) if ei_src else torch.empty((2, 0), dtype=torch.long)
    graph = {"x": x, "edge_index": edge_index, "y": y}
    
    # Save Graph
    base = os.path.splitext(os.path.basename(path))[0]
    torch.save(graph, os.path.join(out_dir, f"{base}.pt"))
    
    # Visualization
    vis_img = draw_boxes(img.copy(), boxes.numpy(), scores=scores.numpy())
    vis_img_pil = Image.fromarray(vis_img)
    vis_img_pil.save(os.path.join(out_dir, f"{base}_vis.jpg"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--crop", choices=["rice","maize","wheat","all"], default=None)
    ap.add_argument("--disease", type=str, default=None)
    ap.add_argument("--limit", type=int, default=999999)
    args = ap.parse_args()

    cfg = load_config(args.config)
    chosen_crop = args.crop or getattr(cfg, "active_crop", "all")
    crops_to_process = list(cfg.crop_paths.keys()) if chosen_crop == "all" else [chosen_crop]

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print("Loading Ensemble Object Detectors...")
    score_t = cfg.detectors.get("score_thresh", 0.35) if hasattr(cfg, "detectors") else 0.35
    models_dict = {}
    models_dict["frcnn"] = load_faster_rcnn(score_t).to(device)
    models_dict["mrcnn"] = load_mask_rcnn(score_t).to(device)
    models_dict["retina"] = load_retinanet(score_t).to(device)
    
    print("Loading EfficientNet-B0 Node Feature Extractor...")
    cnn = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    cnn.classifier = nn.Identity()
    cnn = cnn.to(device)
    cnn.eval()
    for p in cnn.parameters(): p.requires_grad_(False)
    models_dict["cnn"] = cnn

    for current_crop in crops_to_process:
        crop_root = cfg.crop_paths.get(current_crop)
        if not crop_root or not os.path.isdir(crop_root):
            print(f"Warning: Crop folder not found for '{current_crop}' at '{crop_root}'. Skipping.")
            continue
            
        print(f"\n--- Starting Ensemble Processing for crop: {current_crop} ---")
            
        all_classes = discover_classes_single_root(crop_root) if getattr(cfg, "auto_discover_classes", True) else cfg.classes
        all_classes.sort()
        
        diseases = [args.disease] if args.disease else all_classes

        for disease_name in diseases:
            disease_path = os.path.join(crop_root, disease_name)
            if not os.path.isdir(disease_path): continue
            
            image_paths = get_images_from_folder(disease_path)
            if not image_paths: continue

            try: label_idx = all_classes.index(disease_name)
            except ValueError: continue

            out_dir = (cfg.outputs_dir or "outputs/{crop}/{disease}").format(crop=current_crop, disease=disease_name)
            os.makedirs(out_dir, exist_ok=True)

            desc = f"Ensemble {current_crop}/{disease_name}"
            total_images = min(len(image_paths), args.limit)

            for img_path in tqdm(image_paths[:total_images], desc=desc):
                base = os.path.splitext(os.path.basename(img_path))[0]
                pt_path = os.path.join(out_dir, f"{base}.pt")
                vis_path = os.path.join(out_dir, f"{base}_vis.jpg")
                if os.path.exists(pt_path) and os.path.exists(vis_path):
                    continue
                    
                try:
                    img = Image.open(img_path).convert("RGB")
                    process_single_image_ensemble(img, img_path, label_idx, models_dict, device, out_dir, cfg)
                except Exception as e:
                    tqdm.write(f"Skipping {img_path}: {e}")

            with open(os.path.join(out_dir, "classes.json"), "w", encoding="utf-8") as f:
                json.dump({"classes": all_classes, "crop": current_crop, "disease": disease_name, "root": crop_root}, f, indent=2)

if __name__ == "__main__":
    main()
