import torch.nn as nn
from torch_geometric.nn import GCNConv
import torch.nn.functional as F



class ClusterGCN(nn.Module):
    def __init__(self, in_feats, hidden_size, num_classes, num_layers, device):
        super(ClusterGCN, self).__init__()
        self.device = device
        self.num_layers = num_layers
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_feats, hidden_size).to(device))  # 第一层图卷积
        for _ in range(0, num_layers):
            self.convs.append(GCNConv(hidden_size, hidden_size).to(device))  # 中间层图卷积
        self.convs.append(GCNConv(hidden_size, num_classes).to(device))
    def forward(self, data, epoch):
        data = data.to(self.device)
        x, edge_index = data.x, data.edge_index
        for conv in self.convs[:-1]:
            x = F.relu(conv(x, edge_index))
            x = F.dropout(x, training=self.training)
        x = self.convs[-1](x, edge_index)
        return F.log_softmax(x, dim=1)