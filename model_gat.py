import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv


# Encoder -> message passing -> decoder (encode-process-decode).
# Every FEM mesh node is a graph node, every mesh edge is a graph edge.
# The model predicts all 6 output fields at every node in one forward pass.


class NodeEncoder(nn.Module):
    def __init__(self, input_dim=9, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.encoder(x)


class EdgeEncoder(nn.Module):
    def __init__(self, edge_dim=3, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, edge_attr):
        return self.encoder(edge_attr)


class MessagePassingNetwork(nn.Module):
    def __init__(self, hidden_dim=64, heads=4):
        super().__init__()

        # GATv2: each node attends to its mesh neighbours. The attention
        # score of an edge also uses the encoded edge features (dx, dy, length).
        # concat=False -> the 4 heads are averaged, so the output stays
        # hidden_dim wide and the residual connections below work.
        # add_self_loops=False -> the mesh connectivity is used as it is.

        self.conv1 = GATv2Conv(
            hidden_dim, hidden_dim, heads=heads,
            concat=False, edge_dim=hidden_dim,
            add_self_loops=False
        )

        self.conv2 = GATv2Conv(
            hidden_dim, hidden_dim, heads=heads,
            concat=False, edge_dim=hidden_dim,
            add_self_loops=False
        )

        self.conv3 = GATv2Conv(
            hidden_dim, hidden_dim, heads=heads,
            concat=False, edge_dim=hidden_dim,
            add_self_loops=False
        )

    def forward(self, x, edge_index, edge_attr):
        # Residual connections: each layer learns a correction to the
        # previous node state. 3 layers -> information from 3 hops away.
        h1 = F.relu(self.conv1(x, edge_index, edge_attr))
        h1 = h1 + x

        h2 = F.relu(self.conv2(h1, edge_index, edge_attr))
        h2 = h2 + h1

        h3 = F.relu(self.conv3(h2, edge_index, edge_attr))
        h3 = h3 + h2

        return h3


class FieldDecoder(nn.Module):
    def __init__(self, hidden_dim=64, output_dim=6):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
        )

    def forward(self, x):
        return self.decoder(x)


class FEMGNN(nn.Module):
    """
    GATv2 FEM surrogate:
    node encoder -> edge encoder -> 3 GATv2 message-passing
    layers with residual connections -> field decoder.

    165,606 trainable parameters with the default settings.
    """

    def __init__(
        self,
        input_dim=9,
        edge_dim=3,
        hidden_dim=64,
        output_dim=6,
        heads=4,
    ):
        super().__init__()

        self.node_encoder = NodeEncoder(input_dim, hidden_dim)
        self.edge_encoder = EdgeEncoder(edge_dim, hidden_dim)
        self.message_passing = MessagePassingNetwork(hidden_dim, heads)
        self.decoder = FieldDecoder(hidden_dim, output_dim)

    def forward(self, x, edge_index, edge_attr):
        x = self.node_encoder(x)
        edge_attr = self.edge_encoder(edge_attr)
        x = self.message_passing(x, edge_index, edge_attr)
        return self.decoder(x)
