import torch
import torch.nn as nn
from torch_geometric.nn import SGConv
import torch.nn.functional as F



class SGC(nn.Module):
    def __init__(self, input, output, num_layers, device, hidden):
        super(SGC, self).__init__()
        self.device = device
        self.SGC = SGConv(input, output, K=num_layers).to(device)



        # self.layers = nn.ModuleList()
        # self.layers.append(SGConv(input, output).to(device))
        # for i in range(num_layers-2):
        #     self.layers.append(SGConv(output, output).to(device))
        # self.output_layer = SGConv(output, output).to(device)

    def forward(self, data, epoch):
        data.to(self.device)
        x, edge_index = data.x, data.edge_index
        x = self.SGC(x, edge_index)
        # for layer in self.layers:
        #     x = layer(x, edge_index)
        #     x = F.relu(x)
        #     x = F.dropout(x, training=self.training)
        # x = self.output_layer(x, edge_index)
        x = F.log_softmax(x, dim=1)
        return x


