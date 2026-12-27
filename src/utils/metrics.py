import json, os
import matplotlib.pyplot as plt
import numpy as np

def plot_confusion_matrix(cm, class_names, out_path):
    cm = np.array(cm)
    fig = plt.figure()
    plt.imshow(cm, interpolation='nearest')
    plt.title('Confusion Matrix'); plt.colorbar()
    tick = np.arange(len(class_names))
    plt.xticks(tick, class_names, rotation=90)
    plt.yticks(tick, class_names)
    thresh = cm.max() / 2. if cm.size else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout(); plt.ylabel('True label'); plt.xlabel('Predicted label')
    fig.savefig(out_path, bbox_inches='tight'); plt.close(fig)

def write_metrics_json(metrics:dict, out_path:str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
