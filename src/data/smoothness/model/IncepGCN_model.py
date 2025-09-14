import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


class IncepGCNLayer(MessagePassing):
    def __init__(self, in_feats, out_feats, num_convs):
        super(IncepGCNLayer, self).__init__(aggr='cat')
        self.convs = nn.ModuleList([
            nn.Linear(in_feats, out_feats) for _ in range(num_convs)
        ])

    def forward(self, x, edge_index):
        outs = []
        for conv in self.convs:
            x = conv(x)
            outs.append(self.propagate(edge_index, x=x))
        return torch.cat(outs, dim=1)

    def message(self, x_j):
        return x_j

class IncepGCNNet(nn.Module):
    def __init__(self, in_feats, hidden_size, num_classes, num_layers, num_convs, device):
        super(IncepGCNNet, self).__init__()
        self.device = device
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        self.layers.append(IncepGCNLayer(in_feats, hidden_size, num_convs).to(device))
        for _ in range(num_layers - 1):
            self.layers.append(IncepGCNLayer(hidden_size * num_convs, hidden_size, num_convs).to(device))
        self.fc = nn.Linear(hidden_size * num_convs, num_classes, device=device)

    def forward(self, data, epoch):
        data = data.to(self.device)
        x, edge_index = data.x, data.edge_index
        for layer in self.layers:
            x = F.relu(layer(x, edge_index))
        x = self.fc(x)
        return F.log_softmax(x, dim=1)