import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import ChebConv


class ChebNet(nn.Module):
    def __init__(self, in_feats, hidden_size, num_classes, num_layers, K, device):
        super(ChebNet, self).__init__()
        self.num_layers = num_layers
        self.device = device
        self.convs = nn.ModuleList()
        self.convs.append(ChebConv(in_feats, hidden_size, K=K).to(device))
        for _ in range(num_layers - 1):
            self.convs.append(ChebConv(hidden_size, hidden_size, K=K).to(device))
        self.fc = ChebConv(hidden_size, num_classes, K=K).to(device)

    def forward(self, data, epoch):
        data = data.to(self.device)
        x, edge_index = data.x, data.edge_index
        for layer in self.convs:
            x = layer(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, training=self.training)
        x = self.fc(x, edge_index)

        return F.log_softmax(x, dim=1)
