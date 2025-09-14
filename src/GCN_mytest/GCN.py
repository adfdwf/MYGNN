import torch
from torch_geometric.nn.conv import GCNConv
from torch import nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self, input, output, hidden):
        super(Net, self).__init__()
        self.gcn1 = GCNConv(input, hidden)
        self.gcn2 = GCNConv(hidden, output)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.gcn1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.gcn2(x, edge_index)
        x = F.log_softmax(x, dim=1)
        return x



