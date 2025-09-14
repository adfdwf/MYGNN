import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import APPNP, GCNConv


class AppNPNet(nn.Module):
    def __init__(self, input, hidden, output, num_layers, alpha, dropout, device):
        super(AppNPNet, self).__init__()
        self.device = device
        self.lin1 = GCNConv(input, hidden).to(device)
        self.appnp = APPNP(num_layers, alpha).to(device)
        self.lin2 = nn.Linear(hidden, output).to(device)


        # self.input_layer = nn.Linear(input, hidden).to(device)
        # self.APPNP = APPNP(num_layers, alpha, dropout, add_self_loops=True).to(device)
        # self.output_layer = nn.Linear(hidden, output).to(device)


    def forward(self, data,epoce):
        data.to(self.device)
        x, edge_index = data.x, data.edge_index

        x = F.relu(x)
        x = F.relu(self.lin1(x, edge_index))
        x = self.lin2(x)
        x = F.relu(x)
        x = self.appnp(x, edge_index)
        # x = self.input_layer(x)
        # x = F.relu(x)
        # x = F.dropout(x, training=self.training)
        # x = self.APPNP(x, edge_index)
        # x = self.output_layer(x)
        return F.log_softmax(x, dim=1)