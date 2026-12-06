from pathlib import Path
import torch

# ============================================================
# MODEL SELECTION
# ============================================================

# "vanilla" -> custom edge-aware mean-aggregation GNN (model_vanilla.py)
# "gat"     -> GATv2 attention GNN                     (model_gat.py)
MODEL_TYPE = "vanilla"

# ============================================================
# PATHS
# ============================================================

# Folder containing one sub-folder per FEM case (case_000001, case_000002, ...).
# Each case folder holds the CSV files exported by the MATLAB generator
# (see "Dataset format" in README.md).
DATASET_ROOT = Path("data/medium_mesh/fields")

OUTPUT_ROOT = Path(f"gnn_{MODEL_TYPE}_results")
CHECKPOINT_DIR = OUTPUT_ROOT / "checkpoints"
PLOT_DIR = OUTPUT_ROOT / "plots"
REPORT_DIR = OUTPUT_ROOT / "reports"

for p in [OUTPUT_ROOT, CHECKPOINT_DIR, PLOT_DIR, REPORT_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# ============================================================
# DATA
# ============================================================

MAX_CASES = 10_000
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

INPUT_DIM = 9
EDGE_DIM = 3
OUTPUT_DIM = 6

OUTPUT_NAMES = [
    "Ux",
    "Uy",
    "sigma_xx",
    "sigma_yy",
    "tau_xy",
    "von_mises",
]

NODE_FEATURE_NAMES = [
    "x", "y", "E", "nu", "t", "tx", "ty", "BCx", "BCy"
]

EDGE_FEATURE_NAMES = [
    "dx", "dy", "length"
]

# ============================================================
# GNN ARCHITECTURE
# ============================================================

HIDDEN_DIM = 64

# For reference only: both models have 3 message-passing layers written
# out in the model files (conv1, conv2, conv3). Edit the model file to change it.
NUM_MESSAGE_PASSING_LAYERS = 3

# Attention heads -- used only when MODEL_TYPE = "gat"
HEADS = 4

# ============================================================
# TRAINING
# ============================================================

# Number of FEM graphs per optimizer step (not number of nodes).
BATCH_SIZE = 8

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-6

# Maximum possible epochs
NUM_EPOCHS = 1000

# Number of consecutive epochs without validation improvement before stopping.
PATIENCE = 30

GRAD_CLIP_NORM = 5.0

RANDOM_SEED = 42

# Try 2 first on Windows
NUM_WORKERS = 2

PIN_MEMORY = True

# Mixed precision
USE_AMP = True

# ============================================================
# DATA VALIDATION
# ============================================================

# If True, invalid FEM cases are reported and excluded before
# splitting. If False, the program stops at the first invalid case.
EXCLUDE_INVALID_CASES = True

# ============================================================
# MESH TRANSFER EXPERIMENT (train_mesh_transfer.py only)
# ============================================================

# Train/validate on one mesh resolution, test on the others.
MESH_ROOTS = {
    "fine":   Path("data/fine_mesh/fields"),     # lc = 2-6 mm
    "medium": Path("data/medium_mesh/fields"),   # lc = 6-12 mm
    "coarse": Path("data/coarse_mesh/fields"),   # lc = 12-20 mm
}

TRAIN_MESH = "fine"                  # used for train + validation (+ in-distribution test)
EVAL_MESHES = ["medium", "coarse"]   # used ONLY for testing

# If the datasets were generated with the SAME seed (cfg.seed in
# generateFEMDataset.m), case_XXXXXX is the same geometry and load on every
# mesh. Then keep this True: only cases whose fine-mesh version is in the fine
# TEST split are used, otherwise a medium case could be a re-meshed copy of a
# geometry the network trained on (leakage).
# The results in results/mesh_transfer_gatv2 used datasets generated WITHOUT a
# fixed seed, so equal names were different geometries and this filter only
# selected a random subset (no leakage either way).
MATCH_EVAL_CASES_TO_FINE_TEST = True

TRANSFER_OUTPUT_ROOT = Path(f"gnn_{MODEL_TYPE}_mesh_transfer")

# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
