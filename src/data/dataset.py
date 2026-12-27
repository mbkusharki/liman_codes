import os, glob
from typing import List, Dict, Any
from PIL import Image

def discover_classes_single_root(root:str) -> List[str]:
    # returns simple names: ["Brown_Rust", "Fusarium_Head_Blight", "Powdery_Mildew", "healthy"]
    classes = []
    if os.path.isdir(root):
        for name in sorted(os.listdir(root)):
            full = os.path.join(root, name)
            if os.path.isdir(full):
                classes.append(name)
    return classes

class ImageFolderFlat:
    """
    root points to ONE crop folder (e.g., .../raw/rice).
    classes are simple names from subfolders in that root.
    """
    def __init__(self, root:str, classes:List[str]=None, auto_discover:bool=True):
        self.root = root
        self.classes = discover_classes_single_root(root) if auto_discover or not classes else classes
        self.class_to_idx = {c:i for i,c in enumerate(self.classes)}
        self.items = []  # (path, class_idx)

        for cname in self.classes:
            ptn = os.path.join(root, cname, "**", "*.*")
            for fp in glob.glob(ptn, recursive=True):
                if fp.lower().endswith(('.jpg','.jpeg','.png','.bmp','.tif','.tiff')):
                    self.items.append((fp, self.class_to_idx[cname]))
        self.items.sort()

    def __len__(self): return len(self.items)

    def __getitem__(self, idx:int) -> Dict[str, Any]:
        path, y = self.items[idx]
        img = Image.open(path).convert("RGB")
        return {"image": img, "label": y, "path": path}
