"""
Run detailed prediction/visualization for one FEM test case.

Usage:
    python predict.py

The model type (vanilla / gat) is read from the checkpoint, so any
checkpoint produced by train.py or train_mesh_transfer.py works here.
"""

import time
import numpy as np
import torch
import matplotlib.pyplot as plt

from config import *
from dataset import load_fem_graph
from normalization import GraphNormalizer


CHECKPOINT_PATH = CHECKPOINT_DIR / "best_fem_gnn.pt"

# Pick a case from the TEST split (see reports/dataset_split.json)
CASE_FOLDER = DATASET_ROOT / "case_000001"


def main():
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    # Older checkpoints have no "model_type" key -> only the GATv2
    # model stores "heads" in its config.
    model_type = checkpoint.get(
        "model_type",
        "gat" if "heads" in checkpoint["config"] else "vanilla",
    )

    normalizer = GraphNormalizer()
    normalizer.load_state_dict(checkpoint["normalization"])

    if model_type == "gat":
        from model_gat import FEMGNN
    else:
        from model_vanilla import FEMGNN

    # Same hyperparameters as used in training (stored in the checkpoint)
    model = FEMGNN(**checkpoint["config"]).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    graph = load_fem_graph(CASE_FOLDER)
    true = graph.y.numpy().copy()

    graph = normalizer.transform_graph(graph).to(DEVICE)

    # synchronize() so the timer measures the GPU work, not just the launch
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.no_grad():
        pred_norm = model(
            graph.x,
            graph.edge_index,
            graph.edge_attr,
        )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    inference_time = time.perf_counter() - start

    pred = normalizer.inverse_transform_target(
        pred_norm
    ).cpu().numpy()

    print("\n========== SINGLE CASE INFERENCE ==========")
    print("Model:", model_type)
    print("Case:", CASE_FOLDER.name)
    print("Nodes:", true.shape[0])
    print("Inference time:", inference_time, "s")

    for i, name in enumerate(OUTPUT_NAMES):
        error = pred[:, i] - true[:, i]
        mae = np.mean(np.abs(error))
        rmse = np.sqrt(np.mean(error ** 2))
        max_error = np.max(np.abs(error))

        print(f"\n{name}")
        print(f"MAE      : {mae:.6e}")
        print(f"RMSE     : {rmse:.6e}")
        print(f"Max error: {max_error:.6e}")

    # Detailed Von Mises visualization
    pos = graph.pos.cpu().numpy()
    i = OUTPUT_NAMES.index("von_mises")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    sc0 = axes[0].scatter(
        pos[:, 0], pos[:, 1], c=true[:, i], s=4
    )
    axes[0].set_title("FEM Von Mises")
    axes[0].set_aspect("equal")
    fig.colorbar(sc0, ax=axes[0])

    sc1 = axes[1].scatter(
        pos[:, 0], pos[:, 1], c=pred[:, i], s=4
    )
    axes[1].set_title(f"GNN ({model_type}) Von Mises")
    axes[1].set_aspect("equal")
    fig.colorbar(sc1, ax=axes[1])

    error = np.abs(pred[:, i] - true[:, i])
    sc2 = axes[2].scatter(
        pos[:, 0], pos[:, 1], c=error, s=4
    )
    axes[2].set_title("|GNN - FEM|")
    axes[2].set_aspect("equal")
    fig.colorbar(sc2, ax=axes[2])

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
