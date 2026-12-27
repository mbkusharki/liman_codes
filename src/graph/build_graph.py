import torch

def build_grid_graph_from_features(feature_map, target_label:int):
    """
    Constructs a 49-node graph from a [1, C, 7, 7] feature map.
    Each spatial location (1x1 in the feature map) becomes a node.
    Adjacent locations in the 7x7 grid are connected via edges.
    """
    C, H, W = feature_map.shape[1], feature_map.shape[2], feature_map.shape[3]
    n = H * W
    
    # Flatten spatial dimensions to create nodes: [H*W, C] -> e.g., [49, 1280]
    x = feature_map[0].view(C, -1).t().cpu()
    
    # Construct grid edges (up, down, left, right)
    ei_src, ei_dst = [], []
    for r in range(H):
        for c in range(W):
            i = r * W + c
            # Connect to adjacent nodes
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W:
                    j = nr * W + nc
                    ei_src.append(i)
                    ei_dst.append(j)
                    
    edge_index = torch.tensor([ei_src, ei_dst], dtype=torch.long)
    y = torch.tensor([int(target_label)], dtype=torch.long)
    
    return {"x": x, "edge_index": edge_index, "y": y}
