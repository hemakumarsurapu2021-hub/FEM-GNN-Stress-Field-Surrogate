from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

TARGET_FILES = [
    "Ux.csv",
    "Uy.csv",
    "sigma_xx.csv",
    "sigma_yy.csv",
    "tau_xy.csv",
    "von_mises.csv",
]


def read_csv_array(path, dtype=np.float32):
    """
    MATLAB CSV exports have no header row.
    """
    df = pd.read_csv(path, header=None)
    return df.values.astype(dtype)


def load_fem_graph(case_folder):
    """
    Converts one FEM case folder into a PyTorch Geometric graph.

    node_features.csv : [N, 9]  x, y, E, nu, t, tx, ty, BCx, BCy
    coordinates.csv   : [N, 2]  node coordinates (used only for plotting)
    edge_index.csv    : [2, E] or [E, 2]  mesh connectivity, 1-based (MATLAB)
    edge_features.csv : [E, 3]  dx, dy, length
    Ux.csv ... von_mises.csv : [N]  FEM solution at every node (targets)
    """
    case_folder = Path(case_folder)

    node_features = read_csv_array(case_folder / "node_features.csv")
    coordinates = read_csv_array(case_folder / "coordinates.csv")

    edge_index_np = read_csv_array(case_folder / "edge_index.csv", dtype=np.int64)

    # MATLAB -> Python indexing
    edge_index_np = edge_index_np - 1

    # Expected PyG layout: [2, E]
    if edge_index_np.shape[0] != 2:
        edge_index_np = edge_index_np.T

    edge_features = read_csv_array(case_folder / "edge_features.csv")

    targets = []
    for filename in TARGET_FILES:
        values = read_csv_array(case_folder / filename).reshape(-1)
        targets.append(values)

    # [N, 6] -> one row per node, one column per output field
    y_np = np.column_stack(targets)

    data = Data(
        x=torch.tensor(node_features, dtype=torch.float32),
        pos=torch.tensor(coordinates, dtype=torch.float32),
        edge_index=torch.tensor(edge_index_np, dtype=torch.long),
        edge_attr=torch.tensor(edge_features, dtype=torch.float32),
        y=torch.tensor(y_np, dtype=torch.float32),
    )

    data.case_id = case_folder.name
    return data


def list_case_folders(root, max_cases=10_000):
    root = Path(root)
    folders = sorted([p for p in root.iterdir() if p.is_dir()])
    return folders[:max_cases]


def validate_graph(graph):
    """
    Returns (is_valid, reason).

    This catches the common invalid edge_index problem before training.
    """
    problems = []

    if graph.x.ndim != 2 or graph.x.shape[1] != 9:
        problems.append(f"node_features shape={tuple(graph.x.shape)}")

    if graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2:
        problems.append(f"edge_index shape={tuple(graph.edge_index.shape)}")

    if graph.edge_attr.ndim != 2 or graph.edge_attr.shape[1] != 3:
        problems.append(f"edge_attr shape={tuple(graph.edge_attr.shape)}")

    if graph.y.ndim != 2 or graph.y.shape[1] != 6:
        problems.append(f"target shape={tuple(graph.y.shape)}")

    if graph.pos.ndim != 2 or graph.pos.shape[1] != 2:
        problems.append(f"coordinates shape={tuple(graph.pos.shape)}")

    if graph.edge_index.numel() > 0:
        min_idx = int(graph.edge_index.min())
        max_idx = int(graph.edge_index.max())

        if min_idx < 0:
            problems.append(f"negative edge index: {min_idx}")

        if max_idx >= graph.num_nodes:
            problems.append(
                f"edge index out of bounds: max={max_idx}, "
                f"num_nodes={graph.num_nodes}"
            )

    tensors = {
        "x": graph.x,
        "edge_attr": graph.edge_attr,
        "y": graph.y,
        "pos": graph.pos,
    }

    for name, tensor in tensors.items():
        if not torch.isfinite(tensor).all():
            problems.append(f"non-finite values in {name}")

    if graph.x.shape[0] != graph.y.shape[0]:
        problems.append(
            f"node/target mismatch: {graph.x.shape[0]} vs {graph.y.shape[0]}"
        )

    if graph.x.shape[0] != graph.pos.shape[0]:
        problems.append(
            f"node/coordinate mismatch: {graph.x.shape[0]} vs {graph.pos.shape[0]}"
        )

    return len(problems) == 0, "; ".join(problems)


def validate_cases(case_folders):
    valid = []
    invalid = []

    print("\n========== DATASET VALIDATION ==========")

    for i, folder in enumerate(case_folders, start=1):
        try:
            graph = load_fem_graph(folder)
            ok, reason = validate_graph(graph)

            if ok:
                valid.append(folder)
            else:
                invalid.append((folder.name, reason))
                print(f"[INVALID] {folder.name}: {reason}")

        except Exception as exc:
            invalid.append((folder.name, str(exc)))
            print(f"[ERROR]   {folder.name}: {exc}")

        if i % 100 == 0 or i == len(case_folders):
            print(f"Checked {i}/{len(case_folders)}")

    print(f"\nValid cases  : {len(valid)}")
    print(f"Invalid cases: {len(invalid)}")

    return valid, invalid

def build_graph_cache(case_folders, cache_root):
    """
    Convert FEM CSV cases into PyTorch .pt graph files.

    This is done once before training so that subsequent epochs
    do not repeatedly parse CSV files.
    """

    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    total = len(case_folders)

    print("\n========== BUILDING GRAPH CACHE ==========")

    for i, case_folder in enumerate(case_folders, start=1):

        case_folder = Path(case_folder)
        cache_path = cache_root / f"{case_folder.name}.pt"

        if not cache_path.exists():
            graph = load_fem_graph(case_folder)
            torch.save(graph, cache_path)

        if i % 100 == 0 or i == total:
            print(f"Cached {i}/{total}")

    print("Graph cache ready.")


class FEMGraphDataset(Dataset):
    """
    FEM graph dataset.

    If cache_root is supplied, graphs are loaded from .pt files
    instead of repeatedly reading the original CSV files.

    Normalization is still applied when the graph is retrieved.
    """

    def __init__(self, case_folders,  normalizer=None, cache_root=None):
        self.case_folders = [Path(p) for p in case_folders]
        self.normalizer = normalizer

        if cache_root is not None:
            self.cache_root = Path(cache_root)
            self.cache_root.mkdir(parents=True, exist_ok=True)
        else:
            self.cache_root = None

    def __len__(self):
        return len(self.case_folders)

    def _cache_path(self, idx):
        case_id = self.case_folders[idx].name
        return self.cache_root / f"{case_id}.pt"

    def __getitem__(self, idx):

        # ----------------------------------------------------
        # Load cached graph if available
        # ----------------------------------------------------
        if self.cache_root is not None:

            cache_path = self._cache_path(idx)

            if cache_path.exists():
                graph = torch.load(cache_path, map_location="cpu", weights_only=False)

            else:
                graph = load_fem_graph(self.case_folders[idx])
                torch.save(graph,cache_path)

        # ----------------------------------------------------
        # Otherwise load directly from CSV files
        # ----------------------------------------------------
        else:
            graph = load_fem_graph(self.case_folders[idx])

        # ----------------------------------------------------
        # Apply normalization
        # ----------------------------------------------------
        if self.normalizer is not None:
            graph = self.normalizer.transform_graph(graph)

        return graph

    @property
    def case_ids(self):
        return [p.name for p in self.case_folders]
