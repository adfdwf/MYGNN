import torch
import torch.nn.functional as F
import torch.nn as nn

from torch_geometric.nn.conv import GCNConv


class JKNetConcat(torch.nn.Module):
    """An implementation of Jumping Knowledge Network (arxiv 1806.03536) which
    combine layers with concatenation.
    Args:
        in_features (int): Size of each input node.
        out_features (int): Size of each output node.
        n_layers (int): Number of the convolution layers.
        n_units (int): Size of the middle layers.
        aggregation (str): 'sum', 'mean' or 'max'.
                           Specify the way to aggregate the neighbourhoods.
    """
    def __init__(self, in_features, out_features, n_layers=6, n_units=64, device='cpu',
                 aggregation='sum'):
        super(JKNetConcat, self).__init__()
        self.n_layers = n_layers
        self.device = device
        self.jknet_layers = nn.ModuleList()
        self.jknet_layers.append(GCNConv(in_features, n_units).to(device))
        self.dropout0 = torch.nn.Dropout(0.5)
        for i in range(1, self.n_layers):
            self.jknet_layers.append(GCNConv(n_units, n_units).to(device))
        self.last_linear = torch.nn.Linear(n_layers * n_units, out_features, device=device)

    def forward(self, data, epoch):
        data.to(self.device)
        x, edge_index = data.x, data.edge_index
        layer_outputs = []
        for jknet in self.jknet_layers:
            x = F.dropout(F.relu(jknet(x, edge_index)), training=self.training)
            layer_outputs.append(x)
        h = torch.cat(layer_outputs, dim=1)
        h = self.last_linear(h)
        return F.log_softmax(h, dim=1)

