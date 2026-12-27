import os, json, torch
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
import torch.nn.functional as F
import numpy as np
from collections import Counter
from typing import Tuple
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef, confusion_matrix, classification_report
try:
    from torch_geometric.data import Data
    PYG = True
except Exception:
    PYG = False

class GraphDirDataset(Dataset):
    def __init__(self, graphs_dir:str):
        self.paths = [os.path.join(graphs_dir, f) for f in os.listdir(graphs_dir) 
                      if f.endswith(".pt") and "gnn" not in f]
        self.paths.sort()
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx:int):
        # print(f"Loading {self.paths[idx]}")
        try:
            obj = torch.load(self.paths[idx])  # dict with x, edge_index, y
        except Exception as e:
            print(f"Error loading {self.paths[idx]}: {e}")
            raise e
        
        if "x" not in obj:
            print(f"MISSING 'x' in {self.paths[idx]}. Keys: {obj.keys()}")

        if PYG:
            return Data(x=obj["x"].float(), edge_index=obj["edge_index"].long(), y=obj["y"].long())
        class D: pass
        d = D(); d.x=obj["x"].float(); d.edge_index=obj["edge_index"].long(); d.y=obj["y"].long()
        return d

def make_weighted_sampler(dataset):
    # Collect all labels
    targets = []
    print("Computing class weights for sampler...")
    for i in range(len(dataset)):
        try:
            d = dataset[i]
            # Handle both PyG Data object and simple class
            y = d.y.item() if hasattr(d.y, "item") and d.y.numel()==1 else d.y[0].item()
            targets.append(y)
        except Exception:
            targets.append(0) # Fallback

    counts = Counter(targets)
    # Inverse frequency weights
    # w_c = 1 / count_c
    weights_per_class = {c: 1.0/max(count,1) for c, count in counts.items()}
    
    # Assign weight to each sample
    sample_weights = [weights_per_class.get(t, 0) for t in targets]
    
    return WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True), weights_per_class

def split_dataset(ds:Dataset, ratios=(0.7,0.15,0.15), seed=42):
    n = len(ds); n_train = int(ratios[0]*n); n_val = int(ratios[1]*n); n_test = n - n_train - n_val
    g = torch.Generator().manual_seed(seed)
    return random_split(ds, [n_train, n_val, n_test], generator=g)

def _to_device(d, device):
    if hasattr(d, "to"): return d.to(device)
    d.x = d.x.to(device); d.edge_index = d.edge_index.to(device); d.y = d.y.to(device); return d

def run_epoch(model, loader, device, train=True, optimizer=None):
    model.train() if train else model.eval()
    losses, all_y, all_p = [], [], []

    with torch.set_grad_enabled(train):
        for data in loader:
            data = _to_device(data, device)
            logits = model(data)
            loss = F.cross_entropy(logits, data.y)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(loss.item())
            pred = logits.argmax(1).detach().cpu()
            all_p.append(pred); all_y.append(data.y.detach().cpu())
    y_true = torch.cat(all_y).numpy() if all_y else []
    y_pred = torch.cat(all_p).numpy() if all_p else []
    return (sum(losses)/max(1,len(losses))), y_true, y_pred

def compute_metrics(y_true, y_pred, average="macro", target_names=None):
    if len(y_true)==0:
        return dict(acc=0, f1=0, prec=0, rec=0, mcc=0, cm=[[0]], report="")
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average=average, zero_division=0)
    prec= precision_score(y_true, y_pred, average=average, zero_division=0)
    rec = recall_score(y_true, y_pred, average=average, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred) if len(set(y_true))>1 else 0.0
    cm  = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(y_true, y_pred, target_names=target_names, labels=list(range(len(target_names))) if target_names else None, zero_division=0)
    return dict(acc=acc, f1=f1, prec=prec, rec=rec, mcc=mcc, cm=cm, report=report)