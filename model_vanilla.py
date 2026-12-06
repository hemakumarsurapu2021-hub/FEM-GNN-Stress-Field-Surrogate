import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


# Encoder -> message passing -> decoder (encode-process-decode).
# Same encoders, decoder and residual structure as model_gat.py.
# Only the message-passing layer is different (no attention).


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


class EdgeAwareMeanConv(MessagePassing):
    """
    Custom message-passing layer.

    For node i with mesh neighbours j:
        m_ij = MLP([h_j , e_ij])          message from neighbour j
        h_i' = mean_j ( m_ij )            mean over all neighbours

    The edge features e_ij (encoded dx, dy, length) tell the layer
    where the neighbour is, so the message depends on geometry.
    Mean aggregation keeps the scale independent of how many
    neighbours a node has (boundary nodes have fewer neighbours
    than interior nodes).
    """

    def __init__(self, hidden_dim):
        super().__init__(aggr='mean')

        self.message_mlp = nn.Sequential(
            nn.Linear(2*hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x, edge_index, edge_attr):
        # propagate() calls message() for every edge, then aggregates (mean)
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    # x_j = features of the source (neighbour) node of every edge
    def message(self, x_j, edge_attr):
        message_input = torch.cat([x_j, edge_attr], dim=-1)
        return self.message_mlp(message_input)


class MessagePassingNetwork(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()

        self.conv1 = EdgeAwareMeanConv(hidden_dim=hidden_dim)
        self.conv2 = EdgeAwareMeanConv(hidden_dim=hidden_dim)
        self.conv3 = EdgeAwareMeanConv(hidden_dim=hidden_dim)

    def forward(self, x, edge_index, edge_attr):
        # Residual connections, same as in model_gat.py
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
    Custom (vanilla) FEM surrogate:
    node encoder -> edge encoder -> 3 edge-aware mean-aggregation
    message-passing layers with residual connections -> field decoder.

    52,902 trainable parameters with the default settings
    (about 3x fewer than the GATv2 model).
    """

    def __init__(
        self,
        input_dim=9,
        edge_dim=3,
        hidden_dim=64,
        output_dim=6,
    ):
        super().__init__()

        self.node_encoder = NodeEncoder(input_dim, hidden_dim)
        self.edge_encoder = EdgeEncoder(edge_dim, hidden_dim)
        self.message_passing = MessagePassingNetwork(hidden_dim)
        self.decoder = FieldDecoder(hidden_dim, output_dim)

    def forward(self, x, edge_index, edge_attr):
        x = self.node_encoder(x)
        edge_attr = self.edge_encoder(edge_attr)
        x = self.message_passing(x, edge_index, edge_attr)
        return self.decoder(x)
