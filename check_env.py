import torch
print(f"Torch: {torch.__version__}")
print(f"Cuda: {torch.version.cuda}")
print(f"Cuda available: {torch.cuda.is_available()}")
try:
    import torch_geometric
    print(f"PyG: {torch_geometric.__version__}")
except ImportError:
    print("PyG: Not found")
