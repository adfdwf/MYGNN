import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import SAGEConv


class GraphSAGE(nn.Module):
    def __init__(self, in_feats, hidden_size, num_classes, num_layers, device):
        super(GraphSAGE, self).__init__()
        self.device = device
        self.num_layers = num_layers
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_feats, hidden_size).to(device))
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_size, hidden_size).to(device))
        self.fc = nn.Linear(hidden_size, num_classes).to(device)

    def forward(self, data, epoch):
        data = data.to(self.device)
        x, edge_index = data.x, data.edge_index
        for layer in self.convs:
            x = layer(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, training=self.training)
        x = self.fc(x)
        return F.log_softmax(x, dim=1)
