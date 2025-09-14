import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TAGConv


class TAGCNNet(nn.Module):
    def __init__(self, in_feats, hidden_size, num_classes, num_layers, device):
        super(TAGCNNet, self).__init__()
        self.num_layers = num_layers
        self.device = device
        self.convs = nn.ModuleList()
        self.convs.append(TAGConv(in_feats, hidden_size).to(device))  # 第一层图卷积
        self.convs.append(TAGConv(hidden_size, hidden_size).to(device))  # 第一层图卷积

        for _ in range(0, num_layers):
            self.convs.append(TAGConv(hidden_size, hidden_size).to(device))  # 中间层图卷积

        self.convs.append(TAGConv(hidden_size, hidden_size).to(device))

        # self.conv_layer = TAGConv(in_feats, hidden_size, K=num_layers).to(device)
        self.output_layer = TAGConv(hidden_size, num_classes).to(device)

    def forward(self, data, epoch):
        data = data.to(self.device)
        x, edge_index = data.x, data.edge_index

        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)  # 可以根据需要添加激活函数
            x = F.dropout(x, training=self.training)

        x = self.convs[-1](x, edge_index)

        # x = self.conv_layer(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.output_layer(x, edge_index)
        return F.log_softmax(x, dim=1)








