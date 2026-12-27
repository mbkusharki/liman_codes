# GNN Crop Disease Classification

This repository contains a Graph Neural Network (GNN) pipeline for classifying crop diseases (specifically Rice) using a combination of Object Detection and Graph-based learning.

## Project Overview

The pipeline consists of two main stages:
1.  **Inference & Graph Construction**: Converts input images into graph representations using pre-trained object detectors (Faster R-CNN, Mask R-CNN, RetinaNet).
2.  **GNN Training**: Trains a lightweight Graph Attention Network (GAT) on the generated graph data to classify the disease.

## Dataset

The project is configured for the **Rice** dataset with the following classes:
*   `Bacterial_Leaf_Blight`
*   `Rice_Blast`
*   `Rice_Healthy`
*   `Sheath_Blight`

**Note**: To handle class imbalance, we recommend generating a balanced dataset (e.g., ~40 images per class) if running on limited hardware.

## Installation

1.  **Dependencies**:
    Install the required packages using pip:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: This project requires `torch-geometric`. If installation fails, visit the [PyG documentation](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) for platform-specific instructions.*

2.  **File Structure**:
    Ensure your dataset is placed in `datasets/raw/rice/{disease_class}`.

## Execution Steps

### 1. Generate Graph Data (Inference)
Run the inference script to process images and generate `.pt` graph files in `outputs/rice`.

**To process the entire dataset:**
```bash
python main_infer.py --config config.yaml
```

**To process a balanced subset (Recommended for quick testing/CPU):**
Run for each disease individually with limits:
```bash
python main_infer.py --config config.yaml --disease Bacterial_Leaf_Blight
python main_infer.py --config config.yaml --disease Rice_Blast
python main_infer.py --config config.yaml --disease Rice_Healthy --limit 50
python main_infer.py --config config.yaml --disease Sheath_Blight --limit 50
```

### 2. Train the GNN Model
Train the model using the generated graph files.

```bash
python main_train_gnn.py --config config.yaml --epochs 50 --batch_size 8
```

## Results

On a balanced subset (~170 images total, ~40 per class), the model achieved:
*   **Accuracy**: ~83.3%
*   **F1-Score**: ~0.826
*   **Recall**: ~0.874

A confusion matrix and metrics JSON will be saved in `outputs/rice`.

## Troubleshooting

*   **Classes.json overwrite**: If `classes.json` contains only one class, the code should now automatically handle it. If issues persist, verify `fix_classes.py` logic.
*   **Empty Graphs**: If training fails with shape errors, ensure no empty `.pt` files (0 nodes) exist in `outputs/rice`.
