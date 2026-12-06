import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

from config import *
from dataset import (FEMGraphDataset, list_case_folders, 
                     validate_cases, build_graph_cache)
from normalization import GraphNormalizer
from metrics import regression_metrics, per_case_metrics
from plots import (
    plot_training_history,
    plot_metrics_table,
    plot_parity,
    plot_error_distributions,
    plot_relative_error_distributions,
    plot_field_comparison,
    plot_case_metric_distribution,
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(model_type=MODEL_TYPE):
    """
    Returns the selected GNN. Both models share the same encoders,
    decoder and residual structure; only the message-passing layer differs.
    """
    if model_type == "gat":
        from model_gat import FEMGNN
        return FEMGNN(
            input_dim=INPUT_DIM,
            edge_dim=EDGE_DIM,
            hidden_dim=HIDDEN_DIM,
            output_dim=OUTPUT_DIM,
            heads=HEADS,
        )

    if model_type == "vanilla":
        from model_vanilla import FEMGNN
        return FEMGNN(
            input_dim=INPUT_DIM,
            edge_dim=EDGE_DIM,
            hidden_dim=HIDDEN_DIM,
            output_dim=OUTPUT_DIM,
        )

    raise ValueError(f"Unknown MODEL_TYPE: {model_type}")


def evaluate_loader(model, loader, normalizer, collect_records=False):
    model.eval()

    total_loss = 0.0
    total_nodes = 0

    all_true = []
    all_pred = []
    records = []

    # Sum over all node values, divided by the total count at the end,
    # so large and small graphs are weighted by their number of nodes.
    criterion = nn.MSELoss(reduction="sum")

    with torch.no_grad():

        for batch in loader:
            batch = batch.to(DEVICE, non_blocking=True)

            with autocast(device_type="cuda", enabled=(USE_AMP and DEVICE.type == "cuda")):
                pred_norm = model(batch.x, batch.edge_index, batch.edge_attr)
                loss = criterion(pred_norm, batch.y)

            total_loss += loss.item()
            total_nodes += batch.y.numel()

            # Back to physical units for the metrics
            pred = normalizer.inverse_transform_target(pred_norm.float())
            true = normalizer.inverse_transform_target(batch.y.float())

            all_pred.append(pred.cpu().numpy())
            all_true.append(true.cpu().numpy())

            if collect_records:
                # batch.ptr separates individual graphs inside a PyG batch.
                ptr = batch.ptr.cpu().numpy()

                for j in range(len(ptr) - 1):
                    start, end = ptr[j], ptr[j + 1]
                    case_id = batch.case_id[j]

                    records.append({
                        "case_id": case_id,
                        "y_true": true[start:end].cpu().numpy(),
                        "y_pred": pred[start:end].cpu().numpy(),
                    })

    return (
        total_loss / max(total_nodes, 1),
        np.concatenate(all_true, axis=0),
        np.concatenate(all_pred, axis=0),
        records,
    )


def main():
    seed_everything(RANDOM_SEED)

    print("\n" + "=" * 70)
    print(f"FEM GNN TRAINING PIPELINE — model: {MODEL_TYPE}")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Discover and validate cases
    # --------------------------------------------------------

    case_folders = list_case_folders(DATASET_ROOT, MAX_CASES)

    print(f"\nCases discovered: {len(case_folders)}")

    valid_cases, invalid_cases = validate_cases(case_folders)

    pd.DataFrame(
        invalid_cases, columns=["case_id", "reason"]
    ).to_csv(REPORT_DIR / "invalid_cases.csv", index=False)

    if invalid_cases and not EXCLUDE_INVALID_CASES:
        raise RuntimeError(
            "Invalid FEM cases found. Set EXCLUDE_INVALID_CASES=True "
            "to exclude them."
        )

    case_folders = valid_cases

    if len(case_folders) < 3:
        raise RuntimeError("Not enough valid FEM cases.")

    # --------------------------------------------------------
    # 2. 80 / 10 / 10 split
    #    Split is done on whole FEM cases (graphs), never on nodes,
    #    so test geometries are completely unseen during training.
    # --------------------------------------------------------

    train_cases, temp_cases = train_test_split(
        case_folders,
        test_size=VAL_RATIO + TEST_RATIO,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    val_cases, test_cases = train_test_split(
        temp_cases,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    print("\n========== DATA SPLIT ==========")
    print(f"Train      : {len(train_cases)}")
    print(f"Validation : {len(val_cases)}")
    print(f"Test       : {len(test_cases)}")
    print(f"Total      : {len(train_cases) + len(val_cases) + len(test_cases)}")

    split = {
        "train": [p.name for p in train_cases],
        "validation": [p.name for p in val_cases],
        "test": [p.name for p in test_cases],
    }

    with open(REPORT_DIR / "dataset_split.json", "w") as f:
        json.dump(split, f, indent=2)

    # --------------------------------------------------------
    # 3. Build persistent graph cache
    #    CSV -> .pt once, so later epochs do not re-parse CSV files.
    # --------------------------------------------------------

    # One cache folder per dataset: case names (case_000001, ...) repeat
    # across datasets, so a shared folder would silently reuse old graphs.
    # e.g. data/medium_mesh/fields -> graph_cache/medium_mesh_fields
    GRAPH_CACHE_DIR = OUTPUT_ROOT / "graph_cache" / "_".join(DATASET_ROOT.parts[-2:])
    build_graph_cache(case_folders, GRAPH_CACHE_DIR)

    # --------------------------------------------------------
    # 4. Fit normalizer ONLY on training data
    # --------------------------------------------------------

    normalizer = GraphNormalizer()
    normalizer.fit(FEMGraphDataset(train_cases, cache_root=GRAPH_CACHE_DIR))

    torch.save(normalizer.state_dict(), CHECKPOINT_DIR / "normalization.pt")

    train_ds = FEMGraphDataset(train_cases, normalizer=normalizer, cache_root=GRAPH_CACHE_DIR)
    val_ds = FEMGraphDataset(val_cases, normalizer=normalizer, cache_root=GRAPH_CACHE_DIR)
    test_ds = FEMGraphDataset(test_cases, normalizer=normalizer, cache_root=GRAPH_CACHE_DIR)

    # --------------------------------------------------------
    # 5. DataLoaders
    # --------------------------------------------------------

    loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": PIN_MEMORY and DEVICE.type == "cuda",
    }

    if NUM_WORKERS > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    # --------------------------------------------------------
    # 6. Model — selected by MODEL_TYPE in config.py
    # --------------------------------------------------------

    model = build_model(MODEL_TYPE).to(DEVICE)

    print("\n========== MODEL ==========")
    print(model)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print(f"\nTotal parameters    : {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # Mixed precision: forward pass in float16 where safe, GradScaler
    # scales the loss so small float16 gradients do not underflow.
    scaler = GradScaler("cuda", enabled=(USE_AMP and DEVICE.type == "cuda"))

    # --------------------------------------------------------
    # 7. Training
    #    Best model is selected on validation MSE; training stops after
    #    PATIENCE epochs without improvement (early stopping).
    # --------------------------------------------------------

    history = {
        "train_loss": [],
        "val_loss": [],
        "epoch_time": [],
    }

    best_val = float("inf")
    best_state = None
    patience_counter = 0

    print("\n========== TRAINING ==========")

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.perf_counter()

        model.train()
        train_sum = 0.0
        train_count = 0

        for batch in train_loader:
            batch = batch.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type="cuda", enabled=(USE_AMP and DEVICE.type == "cuda")):
                pred = model(batch.x, batch.edge_index, batch.edge_attr)

                loss = criterion(pred, batch.y)
            
            scaler.scale(loss).backward()

            # Unscale first so gradient clipping sees the true gradient norm
            scaler.unscale_(optimizer=optimizer)

            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)

            scaler.step(optimizer)
            scaler.update()

            n = batch.y.numel()
            train_sum += loss.item() * n
            train_count += n

        train_loss = train_sum / max(train_count, 1)

        val_loss, _, _, _ = evaluate_loader(
            model, val_loader, normalizer, collect_records=False
        )

        elapsed = time.perf_counter() - epoch_start

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["epoch_time"].append(elapsed)

        print(
            f"Epoch {epoch:03d} | "
            f"Train MSE: {train_loss:.6e} | "
            f"Val MSE: {val_loss:.6e} | "
            f"Time: {elapsed:.1f}s"
        )

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0

            model_config = {
                "input_dim": INPUT_DIM,
                "edge_dim": EDGE_DIM,
                "hidden_dim": HIDDEN_DIM,
                "output_dim": OUTPUT_DIM,
            }
            if MODEL_TYPE == "gat":
                model_config["heads"] = HEADS

            # Normalization statistics are stored with the weights, so a
            # checkpoint alone is enough for inference (predict.py).
            torch.save(
                {
                    "model_type": MODEL_TYPE,
                    "model_state_dict": best_state,
                    "normalization": normalizer.state_dict(),
                    "config": model_config,
                    "best_val_loss": best_val,
                    "epoch": epoch,
                },
                CHECKPOINT_DIR / "best_fem_gnn.pt",
            )
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    pd.DataFrame(history).to_csv(
        REPORT_DIR / "training_history.csv", index=False
    )

    with open(REPORT_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    plot_training_history(history, PLOT_DIR)

    # --------------------------------------------------------
    # 8. Final TEST evaluation
    # --------------------------------------------------------

    print("\n========== FINAL TEST ==========")

    test_loss, y_true, y_pred, records = evaluate_loader(
        model,
        test_loader,
        normalizer,
        collect_records=True,
    )

    print(f"Test normalized MSE: {test_loss:.6e}")

    metrics_df = regression_metrics(
        y_true, y_pred, OUTPUT_NAMES
    )

    print("\n" + metrics_df.to_string(index=False))

    metrics_df.to_csv(
        REPORT_DIR / "test_metrics.csv", index=False
    )

    case_metrics = per_case_metrics(records, OUTPUT_NAMES)
    case_metrics.to_csv(
        REPORT_DIR / "per_case_metrics.csv", index=False
    )

    # --------------------------------------------------------
    # 9. Complete visualization suite
    # --------------------------------------------------------

    plot_metrics_table(metrics_df, PLOT_DIR)
    plot_parity(y_true, y_pred, OUTPUT_NAMES, PLOT_DIR)
    plot_error_distributions(y_true, y_pred, OUTPUT_NAMES, PLOT_DIR)
    plot_relative_error_distributions(
        y_true, y_pred, OUTPUT_NAMES, PLOT_DIR
    )
    plot_case_metric_distribution(
        case_metrics, OUTPUT_NAMES, PLOT_DIR
    )

    # Representative test case: middle case by test ordering
    # (same case for both models, since the split uses a fixed seed).
    # Full field plots are produced for all six outputs.
    representative = records[len(records) // 2]
    rep_graph = load_graph_for_case(representative["case_id"], test_cases)

    for output_index in range(OUTPUT_DIM):
        plot_field_comparison(
            rep_graph,
            representative["y_true"],
            representative["y_pred"],
            output_index,
            PLOT_DIR,
        )

    # --------------------------------------------------------
    # 10. Summary
    # --------------------------------------------------------

    summary = {
        "model_type": MODEL_TYPE,
        "requested_cases": MAX_CASES,
        "valid_cases_used": len(case_folders),
        "invalid_cases_excluded": len(invalid_cases),
        "train_cases": len(train_cases),
        "validation_cases": len(val_cases),
        "test_cases": len(test_cases),
        "batch_size_graphs": BATCH_SIZE,
        "best_validation_mse": best_val,
        "test_normalized_mse": test_loss,
        "device": str(DEVICE),
        "total_parameters": total_params,
    }

    with open(REPORT_DIR / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n========== COMPLETE ==========")
    print(f"Results saved to: {OUTPUT_ROOT.resolve()}")
    print(f"Plots saved to  : {PLOT_DIR.resolve()}")
    print(f"Reports saved to: {REPORT_DIR.resolve()}")


def load_graph_for_case(case_id, case_paths):
    """
    Helper used only for the representative field visualization.
    """
    from dataset import load_fem_graph

    for path in case_paths:
        if path.name == case_id:
            return load_fem_graph(path)

    raise KeyError(case_id)


if __name__ == "__main__":
    main()
