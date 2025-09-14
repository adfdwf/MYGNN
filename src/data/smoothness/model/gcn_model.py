import torch
from torch_geometric.nn.conv import GCNConv
from torch import nn
import torch.nn.functional as F
from torch.nn.functional import normalize


class GCN(nn.Module):
    def __init__(self, input, output, hidden, num_layers, device):
        super(GCN, self).__init__()
        self.device = device
        self.gcnConv_layers = nn.ModuleList()
        self.gcnConv_layers.append(GCNConv(input, hidden).to(device))
        for i in range(num_layers):
            self.gcnConv_layers.append(GCNConv(hidden, hidden).to(device))
        self.output_layer = GCNConv(hidden, output).to(device)

    def forward(self, data, epoch):
        data.to(self.device)
        x, edge_index = data.x, data.edge_index
        for gcn_layer in self.gcnConv_layers:
            x = gcn_layer(x, edge_index)
            # x = normalize(x, p=2, dim=1)
            x = F.relu(x)
            x = F.dropout(x, training=self.training)
        x = self.output_layer(x, edge_index)
        x = F.log_softmax(x, dim=1)
        return x
