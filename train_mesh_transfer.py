"""
Mesh-transfer experiment.

Train + validate on one mesh resolution (TRAIN_MESH), then test the
same model on held-out cases of the other resolutions (EVAL_MESHES).
Answers: does a model trained on a fine mesh still work on a coarser
discretisation of the same geometries?

Usage:
    python train_mesh_transfer.py
"""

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
                     validate_cases, build_graph_cache, load_fem_graph)
from normalization import GraphNormalizer
from train import build_model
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

# Separate output folder so this experiment does not overwrite train.py results
OUTPUT_ROOT = TRANSFER_OUTPUT_ROOT
CHECKPOINT_DIR = OUTPUT_ROOT / "checkpoints"
PLOT_DIR = OUTPUT_ROOT / "plots"
REPORT_DIR = OUTPUT_ROOT / "reports"
GRAPH_CACHE_ROOT = OUTPUT_ROOT / "graph_cache"   # one sub-folder per mesh (case ids repeat across meshes!)

for p in [OUTPUT_ROOT, CHECKPOINT_DIR, PLOT_DIR, REPORT_DIR, GRAPH_CACHE_ROOT]:
    p.mkdir(parents=True, exist_ok=True)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_loader(model, loader, normalizer, collect_records=False):
    model.eval()

    total_loss = 0.0
    total_nodes = 0
    all_true, all_pred, records = [], [], []
    criterion = nn.MSELoss(reduction="sum")

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE, non_blocking=True)

            with autocast(device_type="cuda", enabled=(USE_AMP and DEVICE.type == "cuda")):
                pred_norm = model(batch.x, batch.edge_index, batch.edge_attr)
                loss = criterion(pred_norm.float(), batch.y)

            total_loss += loss.item()
            total_nodes += batch.y.numel()

            pred = normalizer.inverse_transform_target(pred_norm.float())
            true = normalizer.inverse_transform_target(batch.y.float())

            all_pred.append(pred.cpu().numpy())
            all_true.append(true.cpu().numpy())

            if collect_records:
                ptr = batch.ptr.cpu().numpy()
                for j in range(len(ptr) - 1):
                    start, end = ptr[j], ptr[j + 1]
                    records.append({
                        "case_id": batch.case_id[j],
                        "y_true": true[start:end].cpu().numpy(),
                        "y_pred": pred[start:end].cpu().numpy(),
                    })

    return (
        total_loss / max(total_nodes, 1),
        np.concatenate(all_true, axis=0),
        np.concatenate(all_pred, axis=0),
        records,
    )


def load_graph_for_case(case_id, case_paths):
    for path in case_paths:
        if path.name == case_id:
            return load_fem_graph(path)
    raise KeyError(case_id)


def discover_valid(mesh_name, root, keep_names=None):
    """List case folders of one mesh, optionally filter by name, validate."""
    folders = list_case_folders(root, MAX_CASES)
    print(f"\n[{mesh_name}] cases discovered: {len(folders)}")

    if keep_names is not None:
        keep = set(keep_names)
        folders = [p for p in folders if p.name in keep]
        missing = len(keep) - len(folders)
        print(f"[{mesh_name}] matched to fine test split: {len(folders)} "
              f"(missing in this mesh: {missing})")

    valid, invalid = validate_cases(folders)

    pd.DataFrame(invalid, columns=["case_id", "reason"]).to_csv(
        REPORT_DIR / f"invalid_cases_{mesh_name}.csv", index=False
    )

    if invalid and not EXCLUDE_INVALID_CASES:
        raise RuntimeError(f"Invalid cases in {mesh_name} mesh.")

    return valid


def main():
    seed_everything(RANDOM_SEED)

    print("\n" + "=" * 70)
    print(f"FEM GNN — train/val on '{TRAIN_MESH}', test on "
          f"'{TRAIN_MESH}' (held-out) + {EVAL_MESHES}")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Fine mesh: validate and split (train / val / fine-test)
    # --------------------------------------------------------
    fine_cases = discover_valid(TRAIN_MESH, MESH_ROOTS[TRAIN_MESH])
    if len(fine_cases) < 3:
        raise RuntimeError("Not enough valid fine-mesh cases.")

    train_cases, temp_cases = train_test_split(
        fine_cases, test_size=VAL_RATIO + TEST_RATIO,
        random_state=RANDOM_SEED, shuffle=True,
    )
    val_cases, fine_test_cases = train_test_split(
        temp_cases, test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_SEED, shuffle=True,
    )

    print("\n========== FINE-MESH SPLIT ==========")
    print(f"Train      : {len(train_cases)}")
    print(f"Validation : {len(val_cases)}")
    print(f"Fine test  : {len(fine_test_cases)}")

    # --------------------------------------------------------
    # 2. Medium / coarse test sets
    # --------------------------------------------------------
    test_sets = {f"{TRAIN_MESH}_test": (fine_test_cases, TRAIN_MESH)}

    fine_test_names = [p.name for p in fine_test_cases]
    for mesh in EVAL_MESHES:
        keep = fine_test_names if MATCH_EVAL_CASES_TO_FINE_TEST else None
        cases = discover_valid(mesh, MESH_ROOTS[mesh], keep_names=keep)
        if len(cases) == 0:
            raise RuntimeError(f"No usable test cases for mesh '{mesh}'.")
        test_sets[f"{mesh}_test"] = (cases, mesh)

    split = {
        "train": [p.name for p in train_cases],
        "validation": [p.name for p in val_cases],
        **{name: [p.name for p in cases] for name, (cases, _) in test_sets.items()},
    }
    with open(REPORT_DIR / "dataset_split.json", "w") as f:
        json.dump(split, f, indent=2)

    # --------------------------------------------------------
    # 3. Graph caches — SEPARATE folder per mesh
    #    (case_000001.pt exists in every mesh; one folder would collide)
    # --------------------------------------------------------
    cache_dirs = {m: GRAPH_CACHE_ROOT / m for m in [TRAIN_MESH] + EVAL_MESHES}

    build_graph_cache(train_cases + val_cases, cache_dirs[TRAIN_MESH])
    for name, (cases, mesh) in test_sets.items():
        build_graph_cache(cases, cache_dirs[mesh])

    # --------------------------------------------------------
    # 4. Normalizer: fit on FINE TRAIN only, reused for every test mesh
    # --------------------------------------------------------
    normalizer = GraphNormalizer()
    normalizer.fit(FEMGraphDataset(train_cases, cache_root=cache_dirs[TRAIN_MESH]))
    torch.save(normalizer.state_dict(), CHECKPOINT_DIR / "normalization.pt")

    train_ds = FEMGraphDataset(train_cases, normalizer=normalizer, cache_root=cache_dirs[TRAIN_MESH])
    val_ds = FEMGraphDataset(val_cases, normalizer=normalizer, cache_root=cache_dirs[TRAIN_MESH])

    # --------------------------------------------------------
    # 5. DataLoaders
    # --------------------------------------------------------
    base_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": PIN_MEMORY and DEVICE.type == "cuda",
    }
    persistent = {"persistent_workers": True} if NUM_WORKERS > 0 else {}

    train_loader = DataLoader(train_ds, shuffle=True, **base_kwargs, **persistent)
    val_loader = DataLoader(val_ds, shuffle=False, **base_kwargs, **persistent)

    test_loaders = {}
    for name, (cases, mesh) in test_sets.items():
        ds = FEMGraphDataset(cases, normalizer=normalizer, cache_root=cache_dirs[mesh])
        test_loaders[name] = DataLoader(ds, shuffle=False, **base_kwargs)

    # --------------------------------------------------------
    # 6. Model
    # --------------------------------------------------------
    model = build_model(MODEL_TYPE).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scaler = GradScaler("cuda", enabled=(USE_AMP and DEVICE.type == "cuda"))

    # --------------------------------------------------------
    # 7. Training (validation = fine mesh only -> model selection
    #    never sees medium/coarse)
    # --------------------------------------------------------
    history = {"train_loss": [], "val_loss": [], "epoch_time": []}
    best_val = float("inf")
    best_state = None
    patience_counter = 0

    print("\n========== TRAINING ==========")

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_sum, train_count = 0.0, 0

        for batch in train_loader:
            batch = batch.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda", enabled=(USE_AMP and DEVICE.type == "cuda")):
                pred = model(batch.x, batch.edge_index, batch.edge_attr)
                loss = criterion(pred, batch.y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer=optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()

            n = batch.y.numel()
            train_sum += loss.item() * n
            train_count += n

        train_loss = train_sum / max(train_count, 1)
        val_loss, _, _, _ = evaluate_loader(model, val_loader, normalizer)
        elapsed = time.perf_counter() - epoch_start

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["epoch_time"].append(elapsed)

        print(f"Epoch {epoch:03d} | Train MSE: {train_loss:.6e} | "
              f"Val MSE: {val_loss:.6e} | Time: {elapsed:.1f}s")

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
            model_config = {
                "input_dim": INPUT_DIM, "edge_dim": EDGE_DIM,
                "hidden_dim": HIDDEN_DIM, "output_dim": OUTPUT_DIM,
            }
            if MODEL_TYPE == "gat":
                model_config["heads"] = HEADS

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

    pd.DataFrame(history).to_csv(REPORT_DIR / "training_history.csv", index=False)
    with open(REPORT_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    plot_training_history(history, PLOT_DIR)

    # --------------------------------------------------------
    # 8. Test on fine (held-out), medium, coarse
    # --------------------------------------------------------
    summary_rows = []
    test_mse = {}

    for name, loader in test_loaders.items():
        cases, mesh = test_sets[name]
        print(f"\n========== TEST: {name.upper()} ({len(cases)} cases) ==========")

        out_plots = PLOT_DIR / name
        out_plots.mkdir(parents=True, exist_ok=True)

        loss, y_true, y_pred, records = evaluate_loader(
            model, loader, normalizer, collect_records=True
        )
        test_mse[name] = loss
        print(f"Normalized MSE: {loss:.6e}")

        metrics_df = regression_metrics(y_true, y_pred, OUTPUT_NAMES)
        print(metrics_df.to_string(index=False))
        metrics_df.to_csv(REPORT_DIR / f"{name}_metrics.csv", index=False)

        case_metrics = per_case_metrics(records, OUTPUT_NAMES)
        case_metrics.to_csv(REPORT_DIR / f"{name}_per_case_metrics.csv", index=False)

        m = metrics_df.copy()
        m.insert(0, "test_set", name)
        m.insert(1, "mesh", mesh)
        summary_rows.append(m)

        plot_metrics_table(metrics_df, out_plots)
        plot_parity(y_true, y_pred, OUTPUT_NAMES, out_plots)
        plot_error_distributions(y_true, y_pred, OUTPUT_NAMES, out_plots)
        plot_relative_error_distributions(y_true, y_pred, OUTPUT_NAMES, out_plots)
        plot_case_metric_distribution(case_metrics, OUTPUT_NAMES, out_plots)

        representative = records[len(records) // 2]
        rep_graph = load_graph_for_case(representative["case_id"], cases)
        for output_index in range(OUTPUT_DIM):
            plot_field_comparison(
                rep_graph, representative["y_true"], representative["y_pred"],
                output_index, out_plots,
            )

    # Side-by-side comparison across meshes
    pd.concat(summary_rows, ignore_index=True).to_csv(
        REPORT_DIR / "mesh_comparison_metrics.csv", index=False
    )

    # --------------------------------------------------------
    # 9. Summary
    # --------------------------------------------------------
    summary = {
        "model_type": MODEL_TYPE,
        "train_mesh": TRAIN_MESH,
        "eval_meshes": EVAL_MESHES,
        "match_eval_cases_to_fine_test": MATCH_EVAL_CASES_TO_FINE_TEST,
        "train_cases": len(train_cases),
        "validation_cases": len(val_cases),
        "test_cases": {n: len(c) for n, (c, _) in test_sets.items()},
        "best_validation_mse": best_val,
        "test_normalized_mse": test_mse,
        "device": str(DEVICE),
        "total_parameters": total_params,
    }
    with open(REPORT_DIR / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n========== COMPLETE ==========")
    print(f"Results: {OUTPUT_ROOT.resolve()}")
    print(f"Cross-mesh table: {(REPORT_DIR / 'mesh_comparison_metrics.csv').resolve()}")


if __name__ == "__main__":
    main()
