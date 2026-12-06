from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def savefig(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_training_history(history, outdir):
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(7, 5))
    plt.plot(epochs, history["train_loss"], label="Train")
    plt.plot(epochs, history["val_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Normalized MSE loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    savefig(Path(outdir) / "01_training_validation_loss.png")


def plot_metrics_table(metrics_df, outdir):
    # R2
    plt.figure(figsize=(9, 5))
    plt.bar(metrics_df["output"], metrics_df["R2"])
    plt.axhline(0.0, linestyle="--")
    plt.ylabel("R²")
    plt.title("R² by Output Field")
    plt.xticks(rotation=25, ha="right")
    savefig(Path(outdir) / "02_r2_by_output.png")

    # RMSE
    plt.figure(figsize=(9, 5))
    plt.bar(metrics_df["output"], metrics_df["RMSE"])
    plt.ylabel("RMSE")
    plt.title("RMSE by Output Field")
    plt.xticks(rotation=25, ha="right")
    savefig(Path(outdir) / "03_rmse_by_output.png")

    # MAE
    plt.figure(figsize=(9, 5))
    plt.bar(metrics_df["output"], metrics_df["MAE"])
    plt.ylabel("MAE")
    plt.title("MAE by Output Field")
    plt.xticks(rotation=25, ha="right")
    savefig(Path(outdir) / "04_mae_by_output.png")


def plot_parity(y_true, y_pred, names, outdir, max_points=100_000):
    rng = np.random.default_rng(42)

    for i, name in enumerate(names):
        yt = y_true[:, i]
        yp = y_pred[:, i]

        if len(yt) > max_points:
            idx = rng.choice(len(yt), max_points, replace=False)
            yt = yt[idx]
            yp = yp[idx]

        lo = min(yt.min(), yp.min())
        hi = max(yt.max(), yp.max())

        plt.figure(figsize=(6, 6))
        plt.scatter(yt, yp, s=3, alpha=0.25)
        plt.plot([lo, hi], [lo, hi], linestyle="--")
        plt.xlabel(f"FEM {name}")
        plt.ylabel(f"GNN {name}")
        plt.title(f"Parity Plot: {name}")
        savefig(Path(outdir) / f"05_parity_{name}.png")


def plot_error_distributions(y_true, y_pred, names, outdir):
    for i, name in enumerate(names):
        error = y_pred[:, i] - y_true[:, i]

        plt.figure(figsize=(7, 5))
        plt.hist(error, bins=100)
        plt.xlabel("Prediction error (GNN - FEM)")
        plt.ylabel("Node count")
        plt.title(f"Error Distribution: {name}")
        savefig(Path(outdir) / f"06_error_distribution_{name}.png")


def plot_relative_error_distributions(y_true, y_pred, names, outdir):
    for i, name in enumerate(names):
        rel = np.abs(y_pred[:, i] - y_true[:, i]) / (
            np.abs(y_true[:, i]) + 1e-8
        )
        rel = np.clip(rel, 0, np.percentile(rel, 99.5))

        plt.figure(figsize=(7, 5))
        plt.hist(rel, bins=100)
        plt.xlabel("Absolute relative error")
        plt.ylabel("Node count")
        plt.title(f"Relative Error Distribution: {name}")
        savefig(Path(outdir) / f"07_relative_error_{name}.png")


def plot_field_comparison(graph, y_true, y_pred, output_index, outdir):
    name = ["Ux", "Uy", "sigma_xx", "sigma_yy", "tau_xy", "von_mises"][
        output_index
    ]

    pos = graph.pos.numpy()
    true_field = y_true[:, output_index]
    pred_field = y_pred[:, output_index]
    abs_error = np.abs(pred_field - true_field)

    vmin = min(true_field.min(), pred_field.min())
    vmax = max(true_field.max(), pred_field.max())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    sc0 = axes[0].scatter(pos[:, 0], pos[:, 1], c=true_field, s=4,
                          vmin=vmin, vmax=vmax)
    axes[0].set_title(f"FEM {name}")
    axes[0].set_aspect("equal")
    fig.colorbar(sc0, ax=axes[0])

    sc1 = axes[1].scatter(pos[:, 0], pos[:, 1], c=pred_field, s=4,
                          vmin=vmin, vmax=vmax)
    axes[1].set_title(f"GNN {name}")
    axes[1].set_aspect("equal")
    fig.colorbar(sc1, ax=axes[1])

    sc2 = axes[2].scatter(pos[:, 0], pos[:, 1], c=abs_error, s=4)
    axes[2].set_title(f"|GNN - FEM| {name}")
    axes[2].set_aspect("equal")
    fig.colorbar(sc2, ax=axes[2])

    savefig(Path(outdir) / f"08_field_comparison_{name}.png")


def plot_case_metric_distribution(case_metrics, names, outdir):
    for name in names:
        subset = case_metrics[case_metrics["output"] == name]

        plt.figure(figsize=(7, 5))
        plt.hist(subset["Relative_L2"], bins=60)
        plt.xlabel("Per-case Relative L2 error")
        plt.ylabel("Number of test cases")
        plt.title(f"Test-case Error Distribution: {name}")
        savefig(Path(outdir) / f"09_case_relative_l2_{name}.png")
