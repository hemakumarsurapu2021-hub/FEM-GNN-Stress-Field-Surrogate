# FEM-GNN Stress Field Surrogate

Graph Neural Network surrogates that predict the full displacement and stress fields of a 2D plane-stress FEM problem directly on the unstructured FEM mesh.

Two message-passing models are implemented and compared on the same data:

- **GATv2**: attention-based message passing (`torch_geometric.nn.GATv2Conv`)
- **Vanilla (custom)**: a simple edge-aware message-passing layer with mean aggregation, written from scratch with `torch_geometric.nn.MessagePassing`

**Main result:** with identical data and training settings, the custom vanilla GNN matched GATv2 on all six output fields (von Mises R² 0.973 vs 0.968 on 1,000 unseen test geometries) with **3.1× fewer parameters** (52,902 vs 165,606).

<p align="center">
  <img src="docs/images/vanilla_medium_von_mises_field.png" width="900">
  <br>
  <em>Unseen test case (medium mesh). Left: FEM von Mises stress. Middle: vanilla GNN prediction. Right: absolute error (MPa).</em>
</p>

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Workflow](#workflow)
3. [Graph Representation](#graph-representation)
4. [Models](#models)
5. [Repository Structure](#repository-structure)
6. [File Guide](#file-guide)
7. [Getting Started](#getting-started)
8. [Outputs: Reports and Plots](#outputs-reports-and-plots)
9. [Experimenting](#experimenting)
10. [Results](#results)
11. [Limitations](#limitations)
12. [Metrics](#metrics)
13. [Data Leakage Checks](#data-leakage-checks)
14. [Next Steps](#next-steps)

---

## Project Overview

Running a full FEM solve for every new design is slow. A trained GNN gives the complete displacement and stress field of a new geometry in a single forward pass.

The repository covers the full pipeline:

- **Data generation (MATLAB + Gmsh), in [`dataset_generation/`](dataset_generation).** This is my Q4 FEM solver from [FEM-Stress-Concentration-Pipeline](https://github.com/hemakumarsurapu2021-hub/FEM-Stress-Concentration-Pipeline), extended into an automated dataset generator. Every case is a quarter model of a plate with an elliptical hole in plane stress, with randomly sampled geometry, material, thickness, edge traction and mesh size. Each case is meshed with Gmsh, solved in MATLAB, and its mesh and nodal results are exported as CSV files.
- **GNN surrogate (Python, PyTorch Geometric):** the rest of this repository, described below.

### FEM problem

```text
  y
  ▲
H ┌──────────────────────┐
  │                      │
  │                      │ ◄── traction (tx, ty) on the right edge x = W
  │                      │      tx: normal, ty: tangential (shear)
b ┤╮                     │
  │ ╲                    │
  │  │  ellipse a × b    │
  └──┴───────────────────┘──► x
  0  a                   W

  symmetry BCs:  ux = 0 on x = 0,   uy = 0 on y = 0
```

Sampled independently for every case:

| Parameter | Range | | Parameter | Range |
|---|---|---|---|---|
| Ellipse semi-axes `a`, `b` | 20–35 mm, 35–60 mm | | Young's modulus `E` | 50–210 GPa |
| Plate size `W`, `H` | 200–300 mm | | Poisson's ratio `ν` | 0.25–0.40 |
| Thickness `t` | 3–8 mm | | Traction `tx` (normal), `ty` (shear) | 5–20 MPa, 0–15 MPa |

Element type: 4-node quadrilateral (Q4), 2×2 Gauss integration. The nodal stresses used as targets are Gauss-point stresses averaged per element and then over all elements sharing a node. Details and modelling notes: [`dataset_generation/README.md`](dataset_generation/README.md).

### GNN pipeline

The Python code takes the exported CSV files and:

1. Converts every FEM mesh into a graph (mesh nodes → graph nodes, mesh connectivity → graph edges)
2. Validates every case and excludes broken cases automatically
3. Splits cases 80/10/10 into train/validation/test (split by case, so test geometries are never seen in training)
4. Normalizes features using training-set statistics only
5. Trains a GNN to predict 6 nodal fields: `Ux, Uy, σxx, σyy, τxy, σvm`
6. Evaluates on the held-out test cases with per-field and per-case metrics and plots

---

## Workflow

```text
 dataset_generation/generateFEMDataset.m   (MATLAB + Gmsh)
        │   one folder of CSV files per FEM case
        ▼
 data/<mesh>/fields/case_XXXXXX/*.csv
        │
        ▼
 dataset.py ──── validate cases ──── CSV → PyG graph ──── .pt graph cache
        │
        ▼
 train.py ────── 80/10/10 split ──── normalization.py (fit on train only)
        │                         └── model_vanilla.py  or  model_gat.py
        │
        ├── training loop + early stopping (validation MSE)
        ├── test evaluation ──── metrics.py ──► reports/*.csv, *.json
        └── plots.py ────────────────────────► plots/*.png
        │
        ▼
 predict.py ──── one case, one checkpoint ──► printed errors + von Mises plot
```

---

## Graph Representation

| Item | Content |
|---|---|
| Nodes | FEM mesh nodes |
| Node features (9) | `x, y, E, ν, t, tx, ty, BCx, BCy` (coordinates, material, thickness, traction, BC flags) |
| Edges | FEM mesh connectivity (`edge_index`, converted from MATLAB 1-based indexing) |
| Edge features (3) | `dx, dy, length` |
| Targets (6 per node) | `Ux, Uy, sigma_xx, sigma_yy, tau_xy, von_mises` |

Three datasets were generated. They differ only in the range of the far-field element size `lc`; Gmsh refines the mesh near the hole down to `lc/5`.

| Mesh | `lc` range | Cases used |
|---|---|---|
| Fine | 2–6 mm | 2,000 |
| Medium | 6–12 mm | 10,000 |
| Coarse | 12–20 mm | 9,917 of 10,000 (83 cases had missing CSV files and were excluded automatically) |

The three datasets were generated in separate runs without a fixed random seed, so a case name such as `case_000001` is a **different** geometry and load in each dataset.

---

## Models

Both models use the same encode–process–decode structure. **Only the message-passing layer is different.**

```text
node features (9) ──► Node encoder  9 → 64 → 64
edge features (3) ──► Edge encoder  3 → 64 → 64
                          │
                          ▼
          3 × message-passing layer (64) + residual connections
                          │
                          ▼
                    Decoder  64 → 64 → 32 → 6
```

| | GATv2 (`model_gat.py`) | Vanilla (`model_vanilla.py`) |
|---|---|---|
| Message-passing layer | `GATv2Conv`, 4 heads (averaged), edge features in attention | `EdgeAwareMeanConv`: `m_ij = MLP([h_j, e_ij])`, mean over neighbours |
| Trainable parameters | 165,606 | **52,902** |

Vanilla layer:

```text
m_ij  = MLP( concat(h_j , e_ij) )      message from neighbour j to node i
h_i'  = mean_j ( m_ij )                mean aggregation
h_i  <- ReLU(h_i') + h_i               residual connection
```

GATv2 instead weights each neighbour with a learned attention score computed from the two node states and the edge features. Most of its extra parameters come from the per-head linear projections (4 heads × 64 channels for the source node, target node and edge).

---

## Repository Structure

```text
FEM-GNN-Stress-Field-Surrogate/
│
├── dataset_generation/       # MATLAB + Gmsh FEM dataset generator (own README)
│   ├── generateFEMDataset.m  #   main script: loop over cases
│   ├── sampleDatasetParameters.m, runDatasetCase.m, saveFieldData.m, ...
│   └── Elliptical_Hole_quad.geo
│
├── config.py                 # paths, model selection, hyperparameters
├── dataset.py                # CSV -> PyG graph, validation, graph cache
├── normalization.py          # train-only z-score normalization
├── model_gat.py              # GATv2 model
├── model_vanilla.py          # custom edge-aware mean-aggregation model
├── train.py                  # training + test evaluation + plots
├── train_mesh_transfer.py    # train on one mesh, test on other meshes
├── predict.py                # single-case inference + von Mises plot
├── metrics.py                # per-field and per-case metrics
├── plots.py                  # all result plots
│
├── pretrained/               # best checkpoints (medium mesh, 10k cases)
│   ├── vanilla_medium_mesh_10k.pt
│   └── gatv2_medium_mesh_10k.pt
│
├── results/                  # test metrics, run summaries, training histories
│   ├── medium_mesh_10k/      #   vanilla, gatv2, gatv2_long_training, dataset_split.json
│   ├── fine_mesh_2k/         #   vanilla, gatv2_long_training
│   ├── coarse_mesh_10k/      #   gatv2
│   └── mesh_transfer_gatv2/  #   fine-trained GATv2 tested on fine / medium / coarse
│
├── docs/images/              # figures used in this README
├── data/                     # FEM datasets go here (not tracked by git)
├── requirements.txt
└── LICENSE
```

---

## File Guide

| File | Run it? | What it does | Input | Output |
|---|---|---|---|---|
| `dataset_generation/generateFEMDataset.m` | **Yes** (MATLAB, once per dataset) | Samples parameters, meshes with Gmsh, solves FEM, exports every case. See [its README](dataset_generation/README.md) for all MATLAB files | Parameter ranges, Gmsh path | `data/<mesh>/fields/case_XXXXXX/*.csv`, `fem_dataset.csv` |
| `config.py` | No (edited) | All settings: dataset path, model choice, hyperparameters, output folders | — | Creates output folders when imported |
| `dataset.py` | No (imported) | Reads one case folder of CSVs into a PyG `Data` graph, checks every case for errors, builds the `.pt` graph cache | Case folders in `data/` | Graph objects, `graph_cache/*.pt` |
| `normalization.py` | No (imported) | Z-score normalization of node features, edge features and targets; converts predictions back to mm / MPa | Training graphs | Mean/std tensors (saved inside checkpoints) |
| `model_vanilla.py` | No (imported) | Custom GNN (`EdgeAwareMeanConv`) | Normalized graph | 6 normalized fields per node |
| `model_gat.py` | No (imported) | GATv2 GNN | Normalized graph | 6 normalized fields per node |
| `metrics.py` | No (imported) | MAE, RMSE, R², relative L2, etc., per field and per test case | FEM vs GNN arrays | Pandas tables |
| `plots.py` | No (imported) | All result plots (see [Plots](#plots)) | Metrics, predictions, history | PNG files |
| `train.py` | **Yes** | Full pipeline: validate → split → cache → normalize → train → test → reports → plots | `DATASET_ROOT` | `gnn_<model>_results/` |
| `predict.py` | **Yes** | Loads one checkpoint, predicts one case, prints per-field errors, shows a von Mises comparison window | Checkpoint + one case folder | Console output + figure window |
| `train_mesh_transfer.py` | **Yes** (optional) | Trains on one mesh resolution, tests on all three | `MESH_ROOTS` | `gnn_<model>_mesh_transfer/` |

---

## Getting Started

### 1. Install

```bash
git clone https://github.com/hemakumarsurapu2021-hub/FEM-GNN-Stress-Field-Surrogate.git
cd FEM-GNN-Stress-Field-Surrogate
pip install -r requirements.txt
```

Install PyTorch for your CUDA version first ([pytorch.org](https://pytorch.org/get-started/locally/)), then PyTorch Geometric. A CUDA GPU is recommended: on CPU, mixed precision is switched off automatically and training is much slower.

### 2. Generate the dataset

The dataset is not included in this repository (tens of thousands of cases). Generate it in MATLAB with [`dataset_generation/`](dataset_generation/README.md):

1. Set `cfg.gmshPath`, `cfg.numCases` and `cfg.outputRoot` (e.g. `../data/medium_mesh`) in `generateFEMDataset.m`
2. Set the `lc` range in `sampleDatasetParameters.m` (medium: 6–12 mm)
3. Run `generateFEMDataset` from the `dataset_generation/` folder

This creates:

```text
data/medium_mesh/
    fem_dataset.csv           # one row of scalar results per case (not used for training)
    fields/                   # <- DATASET_ROOT in config.py
        case_000001/
            node_features.csv     # [N, 9]  x, y, E, nu, t, tx, ty, BCx, BCy
            coordinates.csv       # [N, 2]  node coordinates
            edge_index.csv        # [E, 2]  mesh edges, both directions, 1-based (MATLAB)
            edge_features.csv     # [E, 3]  dx, dy, length
            Ux.csv                # [N]     FEM results at every node
            Uy.csv
            sigma_xx.csv
            sigma_yy.csv
            tau_xy.csv
            von_mises.csv
            ...                   # extra files (strains, elements, .msh, results.mat) not used by Python
        case_000002/
        ...
```

All CSV files have no header row (MATLAB export). `N` = number of mesh nodes, `E` = number of directed edges. `dataset.py` accepts `edge_index` as `[E, 2]` or `[2, E]`.

### 3. Run order

| Step | Command / action | What happens |
|---|---|---|
| 0 | Generate the dataset in MATLAB (see above) | One folder per FEM case |
| 1 | Edit `config.py`: set `DATASET_ROOT` and `MODEL_TYPE` | Chooses the data and the model |
| 2 | `python train.py` | Trains and evaluates; everything is saved to `gnn_<model>_results/` |
| 3 | Open `gnn_<model>_results/reports/test_metrics.csv` and `plots/` | Check accuracy (see [Outputs](#outputs-reports-and-plots)) |
| 4 | Set `CHECKPOINT_PATH` and `CASE_FOLDER` in `predict.py`, run `python predict.py` | Inspect one case in detail |
| 5 | Change `MODEL_TYPE` and repeat step 2 | Compare the two models (same seed → same split) |
| 6 | *(optional)* Set `MESH_ROOTS`, `TRAIN_MESH`, `EVAL_MESHES`, run `python train_mesh_transfer.py` | Test generalization to other mesh resolutions |

**Without the dataset**, you can still use the pretrained models: point `CHECKPOINT_PATH` in `predict.py` to a file in `pretrained/`. The model type and normalization statistics are read from the checkpoint. You still need at least one case folder in the format above.

What `train.py` prints while running:

```text
========== DATASET VALIDATION ==========   checked / invalid cases
========== DATA SPLIT ==========           train / validation / test counts
========== BUILDING GRAPH CACHE ==========  first run only; later runs reuse the cache
========== MODEL ==========                layer summary + parameter count
========== TRAINING ==========             Epoch 001 | Train MSE | Val MSE | Time
========== FINAL TEST ==========           per-field metrics table
```

The first run is slower: every CSV is read once and stored as a `.pt` graph in `graph_cache/`.

---

## Outputs: Reports and Plots

`train.py` writes everything into `gnn_<model>_results/`:

### Checkpoints

| File | Content |
|---|---|
| `checkpoints/best_fem_gnn.pt` | Weights of the best validation epoch + normalization stats + model config + model type |
| `checkpoints/normalization.pt` | Normalization stats only |

### Reports

| File | Content |
|---|---|
| `reports/test_metrics.csv` | One row per output field: MAE, RMSE, R², NRMSE, relative L2, correlation, max/median/P95 absolute error, FEM and GNN min/max |
| `reports/per_case_metrics.csv` | MAE, RMSE, R², relative L2, max error for every test case and field: use it to find the worst cases |
| `reports/training_history.csv` / `.json` | Train loss, validation loss and time for every epoch |
| `reports/dataset_split.json` | Case names in train / validation / test |
| `reports/invalid_cases.csv` | Excluded cases and the reason (missing file, bad `edge_index`, NaN, shape mismatch) |
| `reports/run_summary.json` | Case counts, best validation MSE, test MSE, parameter count, device |

### Plots

All plots come from `plots.py`, are called at the end of `train.py`, and are saved in `plots/`. Plots 05–09 are made once per output field (`Ux, Uy, sigma_xx, sigma_yy, tau_xy, von_mises`).

| File | Function | What it shows | What to look for |
|---|---|---|---|
| `01_training_validation_loss.png` | `plot_training_history` | Train and validation loss per epoch | Curves close together = no overfitting |
| `02_r2_by_output.png` | `plot_metrics_table` | Test R² of each field | Which fields are hardest |
| `03_rmse_by_output.png`, `04_mae_by_output.png` | `plot_metrics_table` | RMSE / MAE per field | Error size in physical units |
| `05_parity_<field>.png` | `plot_parity` | GNN vs FEM for every test node (up to 100k points) | Points on the dashed y = x line = correct; spread = error |
| `06_error_distribution_<field>.png` | `plot_error_distributions` | Histogram of (GNN − FEM) | Centered at 0 = no bias |
| `07_relative_error_<field>.png` | `plot_relative_error_distributions` | Histogram of node-wise relative error (clipped at 99.5th percentile) | Inflated where FEM values are near zero |
| `08_field_comparison_<field>.png` | `plot_field_comparison` | FEM field, GNN field, absolute error for one test case (the middle case of the test set) | Where on the geometry the errors are |
| `09_case_relative_l2_<field>.png` | `plot_case_metric_distribution` | Histogram of relative L2 error of each test case | Whether a few cases fail badly |

`train_mesh_transfer.py` produces the same reports and plots once per test mesh (`plots/fine_test/`, `plots/medium_test/`, `plots/coarse_test/`, `reports/<mesh>_test_metrics.csv`, ...), plus `reports/mesh_comparison_metrics.csv` with all meshes in one table.

---

## Experimenting

### Settings in `config.py`

| Setting | Default | What changing it does |
|---|---|---|
| `MODEL_TYPE` | `"vanilla"` | `"vanilla"` or `"gat"` |
| `DATASET_ROOT` | `data/medium_mesh/fields` | Which dataset / mesh resolution to train on |
| `MAX_CASES` | 10,000 | Use fewer cases for a quick test or a data-size study |
| `VAL_RATIO`, `TEST_RATIO` | 0.10, 0.10 | Validation / test fraction (the rest is training) |
| `HIDDEN_DIM` | 64 | Width of every layer; largest effect on parameter count |
| `HEADS` | 4 | GATv2 attention heads (GATv2 only) |
| `BATCH_SIZE` | 8 | Graphs per optimizer step; lower it if GPU memory runs out |
| `LEARNING_RATE`, `WEIGHT_DECAY` | 1e-3, 1e-6 | Adam optimizer settings |
| `NUM_EPOCHS`, `PATIENCE` | 1000, 30 | Maximum epochs, and epochs without validation improvement before stopping |
| `GRAD_CLIP_NORM` | 5.0 | Gradient clipping |
| `USE_AMP` | `True` | Mixed precision (GPU only) |
| `RANDOM_SEED` | 42 | Changes the split and the initialization; run several seeds for error bars |
| `NUM_WORKERS` | 2 | Set to 0 if the DataLoader causes problems on Windows |
| `EXCLUDE_INVALID_CASES` | `True` | `False` stops the run at the first broken case |
| `MESH_ROOTS`, `TRAIN_MESH`, `EVAL_MESHES` | fine → medium, coarse | Mesh-transfer experiment setup |

`predict.py` reads the architecture settings from the checkpoint, so the files in `pretrained/` still load after you change `HIDDEN_DIM` or `HEADS` here.

### Changes in the model files

| Change | Where |
|---|---|
| Aggregation `mean` → `add` or `max` | `aggr='mean'` in `EdgeAwareMeanConv.__init__` (`model_vanilla.py`) |
| Include the receiving node in the message (`[h_i, h_j, e_ij]`) | `message()` in `model_vanilla.py`, and the input size of `message_mlp` |
| Number of message-passing layers | Add or remove `conv` layers in `MessagePassingNetwork` (both model files) |
| Encoder / decoder size | `NodeEncoder`, `EdgeEncoder`, `FieldDecoder` |
| Loss function (e.g. weight stresses more than displacements) | `criterion` in `train.py` |

### Changes in the dataset generator (MATLAB)

| Change | Where |
|---|---|
| Parameter ranges (geometry, material, loads) | `dataset_generation/sampleDatasetParameters.m` |
| Mesh resolution | `lc` range in `sampleDatasetParameters.m` |
| Mesh refinement near the hole (`lc/5` within 20 mm) | `Field[2]` in `dataset_generation/Elliptical_Hole_quad.geo` |
| Number of cases, random seed, output folder | `cfg` block in `dataset_generation/generateFEMDataset.m` |

### Suggested experiments

- Repeat vanilla vs GATv2 with 3–5 seeds to get mean ± std
- Train on 1k / 2k / 5k / 10k cases to see how accuracy scales with data
- Aggregation ablation (`mean` / `add` / `max`) and depth ablation (2–6 layers)
- Run `train_mesh_transfer.py` with `MODEL_TYPE = "vanilla"`

---

## Results

All runs: batch size 8 graphs, Adam (lr 1e-3, weight decay 1e-6), mixed precision, gradient clipping 5.0, random seed 42, one NVIDIA RTX 5060 Ti. Metrics are computed on the **held-out test cases** in physical units (displacements in mm, stresses in MPa). Every number below comes from the CSV/JSON files in [`results/`](results).

### Medium mesh, 10,000 cases (main comparison)

8,000 train / 1,000 validation / 1,000 test cases, identical split for all models.

| Model | Params | Early-stopping patience | Epochs (best) | Test MSE (normalized) | Mean R² (6 fields) | Von Mises R² | Von Mises Rel. L2 |
|---|---|---|---|---|---|---|---|
| GATv2 | 165,606 | 30 | 179 (149) | 0.0446 | 0.956 | 0.968 | 0.090 |
| **Vanilla** | **52,902** | 30 | 261 (231) | **0.0401** | **0.960** | **0.973** | **0.084** |
| GATv2, long training | 165,606 | large | 1000 (715) | 0.0394 | 0.961 | 0.972 | 0.085 |

Per-field test R² (patience 30 for both):

| Field | GATv2 | Vanilla |
|---|---|---|
| Ux | 0.975 | 0.976 |
| Uy | 0.948 | 0.956 |
| σxx | 0.974 | 0.977 |
| σyy | 0.925 | 0.927 |
| τxy | 0.944 | 0.952 |
| σvm | 0.968 | 0.973 |

With the same early-stopping setting the vanilla model is equal or slightly better on every field. GATv2 reaches the same accuracy only with much longer training (1000 epochs, best at epoch 715). Displacements and σxx are learned best; σyy and τxy are the hardest fields.

#### Field comparison on one test case

The figure at the top of this page (vanilla) and the one below (GATv2) show the **same unseen test case**. In each figure the FEM and GNN panels share one color scale, so matching colors mean matching values.

<p align="center">
  <img src="docs/images/gatv2_medium_von_mises_field.png" width="900">
  <br>
  <em>Same test case as the top figure, predicted by GATv2.</em>
</p>

- Both models reproduce the stress concentration at the hole edge (peak ≈ 60 MPa) and the low-stress region away from the hole.
- The errors (right panels) are concentrated around the hole, where the stress gradient is steepest. On this case the largest nodal error is ≈ 4 MPa for vanilla and ≈ 6 MPa for GATv2.
- Far from the hole the error is close to zero for both models.

#### Parity plots and loss curves

| Vanilla | GATv2 |
|---|---|
| <img src="docs/images/vanilla_medium_parity_von_mises.png" width="400"> | <img src="docs/images/gatv2_medium_parity_von_mises.png" width="400"> |
| <img src="docs/images/vanilla_medium_loss.png" width="400"> | <img src="docs/images/gatv2_medium_loss.png" width="400"> |

- **Parity plots (top):** every point is one node of the 1,000 test cases. Both models follow the y = x line closely up to ≈ 60 MPa, where almost all nodes lie. Above that (the few nodes right at the hole edge) the scatter widens; GATv2 tends to under-predict the highest stresses (points below the line at 80–120 MPa).
- **Loss curves (bottom):** train and validation loss stay close for both models, so there is no overfitting. Both curves flatten out before early stopping ends training; the vanilla validation curve is smoother than the GATv2 one.

### Fine mesh, 2,000 cases

1,600 / 200 / 200 cases, identical split for both models.

| Model | Params | Patience | Mean R² | Von Mises R² | Von Mises Rel. L2 |
|---|---|---|---|---|---|
| GATv2 | 165,606 | 30 | 0.915 | 0.923 | 0.139 |
| **Vanilla** | **52,902** | 30 | **0.928** | **0.939** | **0.123** |
| GATv2, long training | 165,606 | large | 0.918 | 0.928 | 0.134 |

The GATv2 patience-30 numbers are the fine-mesh test results of the mesh-transfer run below (same split, same settings). Accuracy is lower than on the medium mesh, most likely because there are 5× fewer training cases.

### Coarse mesh, 10,000 cases (GATv2 only)

| Model | Params | Mean R² | Von Mises R² | Von Mises Rel. L2 |
|---|---|---|---|---|
| GATv2 | 165,606 | 0.965 | 0.975 | 0.080 |

Scores are not directly comparable across mesh resolutions: a coarse mesh resolves the stress peak at the hole less sharply, so its FEM targets are smoother and easier to fit.

### Mesh transfer: train on fine, test on medium and coarse

GATv2 trained on the fine mesh only (`train_mesh_transfer.py`), then tested on held-out cases of all three resolutions. In every row the reference is the FEM solution **on that test mesh**.

The medium and coarse test cases come from the separately generated medium and coarse datasets (50 cases each). Those datasets used their own random parameters, so these are **not** the fine test geometries meshed more coarsely. They are different geometries and loads drawn from the same parameter ranges. None of them was seen in training.

| Test mesh | Test cases | Mean R² | Von Mises R² | Von Mises Rel. L2 | τxy R² | Ux R² |
|---|---|---|---|---|---|---|
| Fine (same as training) | 200 | 0.915 | 0.923 | 0.139 | 0.863 | 0.967 |
| Medium | 50 | 0.857 | 0.864 | 0.195 | 0.712 | 0.955 |
| Coarse | 50 | 0.709 | 0.655 | 0.292 | 0.381 | 0.939 |

| Fine mesh (training resolution) | Coarse mesh (unseen resolution) |
|---|---|
| <img src="docs/images/mesh_transfer_fine_von_mises.png" width="450"> | <img src="docs/images/mesh_transfer_coarse_von_mises.png" width="450"> |

The two images are different test cases (the middle case of each test set).

- **Fine:** the GNN captures the stress concentration at the hole. The largest error is at the bottom-right corner. There the shear traction `ty` acts on a node that is held at `uy = 0`, which gives a sharp local stress peak in the FEM solution that the model under-predicts (see [modelling notes](dataset_generation/README.md#modelling-notes)).
- **Coarse:** the overall pattern is right, but the peak at the hole edge is clearly under-predicted (error up to ≈ 54 MPa at the hole edge).

**Why the scores drop.** Two effects contribute, and this experiment does not separate them:

1. **The reference itself is less accurate on coarser meshes.** The medium and coarse targets are FEM solutions on coarser meshes, and coarse-mesh FEM is less accurate, especially for stresses near the hole. The nodal averaging of stresses smooths peaks further on coarse meshes. A model that learned fine-mesh behaviour can disagree with a coarse-mesh FEM reference even where its prediction is closer to the true solution. Part of the R² drop is therefore a reference mismatch, not model error. This fits the medium mesh: the highest von Mises prediction (132.6 MPa) is slightly *above* the medium FEM peak (127.1 MPa), as expected if the model reproduces the sharper fine-mesh peak.
2. **The model sees inputs it was never trained on.** Coarse graphs have much longer edges (many outside the training range of `dx, dy, length`) and fewer nodes, and 3 message-passing steps cover a much larger physical distance than on the fine mesh.

The data shows that effect 2 is real on the coarse mesh:

- The highest von Mises prediction on the coarse test set is 80.3 MPa, against a coarse FEM peak of 125.2 MPa. A coarse mesh already *under*-estimates the true peak, so a model that reproduced the more accurate fine-mesh solution would predict a *higher* peak than coarse FEM, not a lower one.
- Displacements converge much faster with mesh refinement than stresses, so coarse-mesh FEM displacements are close to the fine-mesh ones. They still drop (Uy R² 0.918 → 0.831).

**Conclusion:** part of the drop on medium and coarse meshes comes from comparing against a less accurate FEM reference. On the coarse mesh the model also genuinely under-predicts the stress concentration, so it does not transfer reliably to much coarser meshes than it was trained on.

The current data cannot measure how large each effect is, because the three datasets contain different geometries. Separating them needs **paired** datasets: the same cases generated at all three `lc` ranges with the same seed (`cfg.seed` in `generateFEMDataset.m`). Then interpolate the fine-mesh FEM solution onto the coarse nodes of the same case and compare (a) coarse FEM vs fine FEM, which is the discretization gap alone, and (b) GNN vs fine FEM, which is the model error against the better reference (see [Next Steps](#next-steps)).

### Training time

Median time per epoch on the RTX 5060 Ti:

| Dataset | GATv2 | Vanilla |
|---|---|---|
| Medium, 10k cases | 31.8 s | 11.8 s |
| Fine, 2k cases | 31.7 s | 6.0 s |

These timings come from single runs. Repeat runs of the same GATv2 configuration on the coarse mesh varied between 11 and 32 s/epoch, so treat the timings as indicative, not a controlled benchmark. The parameter count (3.1× smaller) is the reliable efficiency result.

---

## Limitations

- All results are single runs with seed 42 (no multi-seed statistics), so small differences (< 0.01 in R²) should not be over-interpreted.
- σyy and τxy are the hardest fields (Rel. L2 ≈ 0.2–0.27 on the medium mesh); the largest errors are near the hole, where stress gradients are highest.
- The mesh-transfer medium/coarse test sets contain only 50 cases each, and only GATv2 was tested for mesh transfer.
- Neither model is rotation-equivariant: the network sees raw `x, y, dx, dy`, so a rotated geometry is a new input to it.
- Targets are nodal-averaged FEM stresses, which under-estimate the peak at the hole, more on coarse meshes.
- With shear traction `ty ≠ 0` the quarter model is not a uniformly loaded full plate, and the bottom-right corner (shear traction on a node with `uy = 0`) has a local stress peak. The dataset is a valid set of boundary-value problems for a surrogate, but not a classical stress-concentration benchmark ([modelling notes](dataset_generation/README.md#modelling-notes)).

---

## Metrics

For every output field: MAE, RMSE, R², normalized RMSE, relative L2 error, correlation, max / median / 95th-percentile absolute error.

- **R²** = 1 − Σ(GNN − FEM)² / Σ(FEM − mean(FEM))², over all test nodes
- **Relative L2 error** = ‖GNN − FEM‖₂ / ‖FEM‖₂, over all test nodes
- **Test MSE (normalized)** = MSE in the normalized (z-score) space, averaged over all fields; this is the training loss

MAPE is not used: displacement and stress components cross zero, which makes percentage errors unstable.

---

## Data Leakage Checks

- The split is done on whole FEM cases, never on individual nodes.
- Normalization statistics are computed on the training cases only and reused unchanged for validation and test.
- The best checkpoint is selected on validation loss; the test set is used once, at the end.
- In the mesh-transfer experiment, the medium/coarse test cases come from separately generated datasets with their own random geometries, so none of them was seen in training. If paired datasets are generated with the same seed, `MATCH_EVAL_CASES_TO_FINE_TEST = True` in `config.py` keeps only cases whose fine-mesh version is in the fine test split.

---

## Next Steps

- Generate paired fine/medium/coarse datasets (same seed, only `lc` changed) and separate discretization error from model error in the mesh-transfer experiment, as described above.
- Train on mixed mesh resolutions to make the model resolution-independent.
- Multi-seed comparison of vanilla vs GATv2.
- This project led into my M.Tech research at IISc on **rotation-equivariant GNNs (MeshGraphNets, MACE) for FEM stress-field prediction**, which aims for models whose predictions transform correctly when the geometry is rotated.

---

## Author

**Surapu Hema Kumar**
M.Tech Mechanical Engineering, Indian Institute of Science (IISc), Bengaluru
