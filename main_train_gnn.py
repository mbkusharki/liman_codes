import argparse, os, json, torch
from torch_geometric.loader import DataLoader
from src.config import load_config
from src.gnn.model import TinyGAT, TinyGCN
from src.gnn.train_eval import GraphDirDataset, split_dataset, run_epoch, compute_metrics, make_weighted_sampler
from src.utils.metrics import plot_confusion_matrix, write_metrics_json

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--crop", choices=["rice","maize","wheat","all"], default=None,
                    help="Override active_crop in config. Use 'all' to process all crops.")
    ap.add_argument("--graphs_dir", default=None)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--model", choices=["gat","gcn"], default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    chosen_crop = args.crop or getattr(cfg, "active_crop", "all")
    crops_to_process = list(cfg.crop_paths.keys()) if chosen_crop == "all" else [chosen_crop]

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    epochs = args.epochs or cfg.gnn["epochs"]
    model_name = args.model or cfg.gnn["model"]

    for current_crop in crops_to_process:
        print(f"\n{'='*50}\nStarting GNN Training for {current_crop.upper()}\n{'='*50}")
        out_dir = (cfg.outputs_dir or "outputs/{crop}").format(crop=current_crop)
        graphs_dir = args.graphs_dir or out_dir

        meta_path = os.path.join(graphs_dir, "classes.json")
        if not os.path.exists(meta_path):
            print(f"Warning: {meta_path} not found. Did you run inference for {current_crop}? Skipping.")
            continue

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        classes = meta["classes"]; in_ch = 1280; out_ch = len(classes)

        ds = GraphDirDataset(graphs_dir)
        if len(ds) == 0:
            print(f"Warning: No graphs found in {graphs_dir}. Skipping.")
            continue

        train_ds, val_ds, test_ds = split_dataset(ds, (0.7,0.15,0.15), seed=42)

        # Weighted sampling for class imbalance
        sampler, weights_dict = make_weighted_sampler(train_ds)
        # Convert dict to tensor ordered by class ID (0..N-1)
        cw = [weights_dict.get(i, 0.0) for i in range(len(classes))]
        print(f"Class Weights computed for sampling: {cw}")

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, shuffle=False)
        val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False)
        test_loader  = DataLoader(test_ds,  batch_size=1, shuffle=False)

        if model_name == "gat":
            model = TinyGAT(in_ch, cfg.gnn["hidden_dim"], out_ch, cfg.gnn["heads1"], cfg.gnn["heads2"], cfg.gnn["dropout"])
        else:
            model = TinyGCN(in_ch, cfg.gnn["hidden_dim"], out_ch, cfg.gnn["dropout"])

        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.gnn["lr"])

        best_f1, best_state = -1, None
        for ep in range(1, epochs+1):
            tr_loss, _, _ = run_epoch(model, train_loader, device, True, opt)
            vl_loss, vy, vp = run_epoch(model, val_loader, device, False)
            val_m = compute_metrics(vy, vp, average="macro")
            print(f"[{current_crop}] Epoch {ep}/{epochs}: train_loss={tr_loss:.4f} val_loss={vl_loss:.4f} F1={val_m['f1']:.3f}")
            if val_m["f1"] > best_f1:
                best_f1 = val_m["f1"]; best_state = model.state_dict().copy()

        if best_state is not None:
            model.load_state_dict(best_state)

        ts_loss, ty, tp = run_epoch(model, test_loader, device, False)
        test_m = compute_metrics(ty, tp, average="macro", target_names=classes)
        write_metrics_json(test_m, os.path.join(out_dir, f"{current_crop}_gnn_test_metrics.json"))
        plot_confusion_matrix(test_m["cm"], classes, os.path.join(out_dir, f"{current_crop}_gnn_confusion_matrix.png"))
        torch.save({"model": model.state_dict(), "classes": classes, "crop": current_crop, "config": cfg.__dict__},
                   os.path.join(out_dir, f"{current_crop}_gnn_{model_name}.pt"))
        print(f"\n[{current_crop}] Test Classification Report:\n" + test_m["report"])
        print(f"[{current_crop}] Confusion Matrix:\n{test_m['cm']}")
        print(f"[{current_crop}] Test metrics (macro): Acc={test_m['acc']:.3f}, F1={test_m['f1']:.3f}, Prec={test_m['prec']:.3f}, Rec={test_m['rec']:.3f}, MCC={test_m['mcc']:.3f}")

if __name__ == "__main__":
    main()
