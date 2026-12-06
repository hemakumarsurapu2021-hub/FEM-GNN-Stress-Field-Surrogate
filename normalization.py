import torch


class GraphNormalizer:
    """
    Computes feature statistics using ONLY the training cases.

    This prevents validation/test information from leaking into training.

    Every node feature, edge feature and target field is scaled to
    zero mean / unit std (z-score). The network is trained in this
    normalized space; inverse_transform_target() brings predictions
    back to physical units (mm, MPa) for metrics and plots.
    """

    def __init__(self, eps=1e-8):
        self.eps = eps
        self.node_mean = None
        self.node_std = None
        self.edge_mean = None
        self.edge_std = None
        self.target_mean = None
        self.target_std = None

    def fit(self, graphs_or_dataset):
        node_sum = node_sq_sum = None
        edge_sum = edge_sq_sum = None
        target_sum = target_sq_sum = None

        node_count = edge_count = target_count = 0

        print("\nFitting normalization statistics on TRAINING data only...")

        # Running sums over all nodes/edges of all training graphs,
        # so the full dataset never has to be held in memory.

        for i in range(len(graphs_or_dataset)):
            graph = graphs_or_dataset[i]

            x = graph.x.double()
            e = graph.edge_attr.double()
            y = graph.y.double()

            if node_sum is None:
                node_sum = x.sum(dim=0)
                node_sq_sum = (x ** 2).sum(dim=0)
                edge_sum = e.sum(dim=0)
                edge_sq_sum = (e ** 2).sum(dim=0)
                target_sum = y.sum(dim=0)
                target_sq_sum = (y ** 2).sum(dim=0)
            else:
                node_sum += x.sum(dim=0)
                node_sq_sum += (x ** 2).sum(dim=0)
                edge_sum += e.sum(dim=0)
                edge_sq_sum += (e ** 2).sum(dim=0)
                target_sum += y.sum(dim=0)
                target_sq_sum += (y ** 2).sum(dim=0)

            node_count += x.shape[0]
            edge_count += e.shape[0]
            target_count += y.shape[0]

            if (i + 1) % 100 == 0 or i + 1 == len(graphs_or_dataset):
                print(f"Stats: {i + 1}/{len(graphs_or_dataset)} cases")

        self.node_mean = node_sum / node_count
        self.edge_mean = edge_sum / edge_count
        self.target_mean = target_sum / target_count

        node_var = node_sq_sum / node_count - self.node_mean ** 2
        edge_var = edge_sq_sum / edge_count - self.edge_mean ** 2
        target_var = target_sq_sum / target_count - self.target_mean ** 2

        self.node_std = torch.sqrt(torch.clamp(node_var, min=0) + self.eps)
        self.edge_std = torch.sqrt(torch.clamp(edge_var, min=0) + self.eps)
        self.target_std = torch.sqrt(torch.clamp(target_var, min=0) + self.eps)

        # Guard against dividing by ~0 for (near-)constant features.
        self.node_std[self.node_std < self.eps] = 1.0
        self.edge_std[self.edge_std < self.eps] = 1.0
        self.target_std[self.target_std < self.eps] = 1.0

    def transform_graph(self, graph):
        node_mean = self.node_mean.float().to(graph.x.device)
        node_std = self.node_std.float().to(graph.x.device)
        edge_mean = self.edge_mean.float().to(graph.edge_attr.device)
        edge_std = self.edge_std.float().to(graph.edge_attr.device)
        target_mean = self.target_mean.float().to(graph.y.device)
        target_std = self.target_std.float().to(graph.y.device)

        graph.x = (graph.x - node_mean) / node_std
        graph.edge_attr = (graph.edge_attr - edge_mean) / edge_std
        graph.y = (graph.y - target_mean) / target_std

        return graph

    def inverse_transform_target(self, y):
        return (
            y * self.target_std.to(y.device)
            + self.target_mean.to(y.device)
        )

    def state_dict(self):
        return {
            "node_mean": self.node_mean,
            "node_std": self.node_std,
            "edge_mean": self.edge_mean,
            "edge_std": self.edge_std,
            "target_mean": self.target_mean,
            "target_std": self.target_std,
        }

    def load_state_dict(self, state):
        for key, value in state.items():
            setattr(self, key, value)
