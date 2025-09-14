from copy import deepcopy
import random

from scipy.sparse import coo_matrix
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import add_remaining_self_loops
from torch_geometric.nn.conv.gcn_conv import gcn_norm
import torch.nn.functional as F
from torch import nn
import torch
from torch import Tensor
import torch_sparse.tensor
from torch_scatter import scatter_add
from torch_sparse import SparseTensor, matmul
import numpy as np


def get_old_feature_insert_edge(x, edge_index_old, edge_index_new):
    num_old_edge = edge_index_old.shape[1]
    num_new_edge = edge_index_new.shape[1]
    insert = num_new_edge - num_old_edge
    insert_edge_index = edge_index_new.t()[-insert:].t().contiguous()
    edge_index_numpy = insert_edge_index[0].cpu().numpy()
    unique_index = np.unique(edge_index_numpy)
    old_x = deepcopy(x)
    x[unique_index, :] = 0
    old_x = old_x - x
    return old_x, insert_edge_index


def get_inc_1(edge_index, edge_weight=None, num_nodes=None):
    """
    求有向图的关联矩阵
    :param edge_index: 邻接矩阵,[2, num_edge]
    :param edge_weight: 权重矩阵
    :param num_nodes: 节点数量
    :return:
    """
    # 点数
    if num_nodes is None:
        num_nodes = int(edge_index.max()) + 1
    # 取出边为出的节点编号
    row_index = edge_index[0]
    # 取出 边为入的节点编号
    col_index = edge_index[1]
    # 只取出一半的边 （无向图的表示是用两个有向边表示的）
    mask = row_index >= col_index
    row_index = row_index[mask]
    col_index = col_index[mask]
    # 得到边数  numel() 方法为返回数组中元素的个数
    edge_num = row_index.numel()
    row = torch.cat([torch.arange(edge_num), torch.arange(edge_num)]).to(row_index.device)
    col = torch.cat([row_index, col_index])
    value = torch.cat([torch.ones(edge_num), -1 * torch.ones(edge_num)]).to(row_index.device)
    inc = SparseTensor(row=row, rowptr=None, col=col, value=value,
                       sparse_sizes=(edge_num, num_nodes))

    return inc


def get_inc_n(adj_t, edge_weight=None, num_nodes=None, n=1):
    # 计算n阶关联矩阵
    """
    计算多阶关联矩阵
    :param adj_t: 邻接矩阵
    :param edge_weight: 权重矩阵
    :param num_nodes: 节点个数
    :return: 第一个值为二阶邻接关联矩阵，第二个为二阶图的边的表示形式
    """
    # 由于数据量
    adj_t = adj_t.to('cpu')
    # 点数
    size = adj_t.sizes()[1]
    # 计算距离为2的邻接矩阵
    # adj 表示一阶邻接矩阵 adj_2_all 二阶的所有边的邻接矩阵 adj_2 二阶邻接矩阵
    adj = adj_t.to_dense()
    adj_t_2_all = adj_t @ adj_t

    if n > 2:
        # 计算剩下的n-2次
        for i in range(n - 2):
            adj_t_2_all = adj_t_2_all @ adj_t
    adj_2_all = adj_t_2_all.to_dense()

    # 计算对角线上的元素
    diag = torch.diag(adj_2_all)
    a_diag = torch.diag_embed(diag)
    adj_2_all = adj_2_all - a_diag
    # 将大于1的位置改为1，其他位置改为0
    adj_2_all = torch.where(adj_2_all > 0, 1, 0)
    # 计算去掉一阶的二阶邻接矩阵（该矩阵中ij元素的含义为，第i个点到第j个点两步可以到达的路径条数）
    adj_2 = adj_2_all - adj
    adj_2_temp = coo_matrix(adj_2)
    row_index = adj_2_temp.row
    col_index = adj_2_temp.col
    mask = row_index >= col_index
    row_index = row_index[mask]
    col_index = col_index[mask]
    # 由于此时数据量一定会很大达到亿级别，所以此时只随机选取五万条边
    if len(row_index) > 100000:
        index = random.sample(range(0, len(row_index)), int(0.01 * len(row_index)))
    else:
        index = random.sample(range(0, len(row_index)), int(0.2 * len(row_index)))
    # index = range(0, len(row_index))
    row_index = row_index[index]
    col_index = col_index[index]
    indices = np.vstack((row_index, col_index))
    adj_2_t = torch.LongTensor(indices)
    edge_num = row_index.size
    row_index = torch.from_numpy(row_index).type(torch.LongTensor)
    col_index = torch.from_numpy(col_index).type(torch.LongTensor)
    row = torch.cat([torch.arange(edge_num), torch.arange(edge_num)])
    col = torch.cat([row_index, col_index])
    value = torch.cat([torch.ones(edge_num), -1 * torch.ones(edge_num)])
    # SparseTensor 中参数：
    # row：非零值的行下标。col：非零值的列下标。value:对应于索引的非零值。sparse_sizes稀疏矩阵的大小
    inc_2 = SparseTensor(row=row, rowptr=None, col=col, value=value,
                         sparse_sizes=(edge_num, size))
    return inc_2, adj_2_t

    # # 图中节点的数量
    # num_nodes = int(edge_index.max()) + 1 if edge_index is not None else num_nodes
    # # 添加自循环避免度为0的点
    # # add_remaining_self_loops 方法为添加自环
    # # edge_index 边的存储，edge_weight  边的权重，fill_value 填充值，num_nodes 图中节点数量
    # edge_index = add_remaining_self_loops(edge_index=edge_index, fill_value=1.0, num_nodes=num_nodes)
    # # 计算每个节点的度


def inc_norm(inc, edge_index, num_nodes=None, edge_weight=None, device='cpu'):
    """
    将关联矩阵归一化
    :param device:
    :param edge_weight: 权重矩阵
    :param num_nodes: 节点个数
    :param edge_index: 边的表示形式
    :param inc: 关联矩阵
    :return:
    """
    inc = inc.to(device)
    edge_index = edge_index.to(device)
    if edge_weight is None:
        edge_weight = torch.ones((edge_index.size(1),), device=device)
    # 计算图中节点个数
    num_nodes = int(edge_index.max()) + 1 if edge_index is None else num_nodes
    # 添加自循环
    edge_index, edge_weight_self_loops = add_remaining_self_loops(edge_index, edge_weight, 1.0, num_nodes)
    row, col = edge_index[0], edge_index[1]
    # 计算每个节点的度
    deg = scatter_add(edge_weight_self_loops, col, dim=0)
    norm_deg = deg.pow(-0.5)
    norm_inc = torch_sparse.mul(inc, norm_deg.view(1, -1))
    return norm_inc


if __name__ == "__main__":
    # data = dataset.load_data()
    # edge_index = dataset.load_data().edge_index
    x = torch.tensor([[2, 2, 0, 1], [0, 0, 2, 1], [2, 1, 1, 0], [1, 2, 2, 1], [1, 1, 0, 1]], dtype=float)
    edge_index = torch.tensor([[0, 2, 0, 4, 1, 4, 1, 3, 2, 3, 3, 4],
                               [2, 0, 4, 0, 4, 1, 3, 1, 3, 2, 4, 3]])
    row = edge_index[0]
    col = edge_index[1]
    value = torch.as_tensor(torch.ones(edge_index.shape[1]))
    adj_t = SparseTensor(row=row, col=col, rowptr=None, value=value, sparse_sizes=(x.shape[0], x.shape[0]))
    # inc, edge_index_2 = get_inc_n(adj_t=adj_t)
    inc = get_inc_1(edge_index=edge_index)
    adj = gcn_norm(adj_t, edge_weight=None, num_nodes=x.size(-2), dtype=x.dtype)

    # inc_norm(inc, edge_index_2)

    # print(edge_index)
    # inc = get_inc(edge_index=dataset.load_data().edge_index)
    # print(inc_norm(inc=inc, edge_index=edge_index))
    # x = torch.tensor([[2, 2, 0, 1], [0, 0, 2, 1], [2, 1, 1, 0], [1, 2, 2, 1], [1, 1, 0, 1]], dtype=float)
    # edge_weight = None

    # edge_index, lapla = gcn_norm(edge_index, edge_weight, x.size(-2), dtype=x.dtype)
    # print(edge_index)
    # print(lapla)


class Prop(MessagePassing):
    """
    网络卷积层
    """

    def __init__(self, K: int,
                 lambda1: float = None,
                 lambda2: float = None,
                 lambda3: float = None,
                 dropout: float = 0,
                 device: str = 'cpu',
                 **kwargs):
        super(Prop, self).__init__(aggr='add', **kwargs)
        self.K = K
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3
        self.dropout = dropout
        self.device = device
        self._cached_inc = None
        self._cached_edge_index = None
        self._cached_inc_2 = None

    def reset_parameters(self):
        self._cached_inc = None
        self._cached_edge_index = None
        self._cached_inc_2 = None

    def forward(self, x: Tensor, edge_index, adj_t, edge_weight=None, n=1):
        """
        :param adj_t: 压缩表示的邻接矩阵
        :param x: 特征矩阵
        :param edge_index: 边表示形式
        :param edge_weight: 权重
        :return:
        """
        if self.K <= 0:
            return x
        # unnormalized_edge_index 中存放没有正则化的边关系
        self.unnormalized_edge_index = edge_index
        # 得到一阶关联矩阵
        cache = self._cached_inc
        if cache is None:
            inc = get_inc_1(edge_index=edge_index, num_nodes=x.shape[0])
            # 将一阶关联矩阵归一化
            norm_inc = inc_norm(inc=inc, num_nodes=x.shape[0], edge_index=edge_index, device=self.device,
                                edge_weight=edge_weight)
            self.init_z_1 = torch.zeros((inc.sizes()[0], x.size()[-1]), device=self.device)
            norm_inc = norm_inc.to(self.device)
            self._cached_inc = norm_inc
        else:
            norm_inc = self._cached_inc
        # 计算多阶关联矩阵和二阶边的表示形式
        cache = self._cached_inc_2
        if cache is None:
            inc_2, edge_index_2 = get_inc_n(adj_t=adj_t)
            # 将多阶关联矩阵归一化
            norm_inc_2 = inc_norm(inc=inc_2, num_nodes=x.shape[0], edge_index=edge_index_2, device=self.device)
            self.init_z_2 = torch.zeros((inc_2.sizes()[0], x.size()[-1]), device=self.device)
            norm_inc_2 = norm_inc_2.to(self.device)
            self._cached_inc_2 = norm_inc_2
        else:
            norm_inc_2 = self._cached_inc_2
        cache = self._cached_edge_index
        if cache is None:
            # 返回处理后的邻接矩阵
            edge_index = gcn_norm(adj_t, edge_weight, x.size(self.node_dim), False, dtype=x.dtype)
            self._cached_edge_index = edge_index
        else:
            edge_index = self._cached_edge_index
        # 初始化一个z矩阵在梯度下降的时候使用

        hh = x
        x = self.model_forward(x=x, hh=hh, K=self.K, edge_index=edge_index, inc=norm_inc, inc_2=norm_inc_2)
        return x

    def model_forward(self, x, hh, K, edge_index, inc, inc_2):
        # gcn传播前边的参数
        lambda1 = self.lambda1
        # 一阶关联矩阵前边的参数
        lambda2 = self.lambda2
        # 二阶关联矩阵前的参数
        lambda3 = self.lambda3

        gamma = 1 / (1 + lambda1)
        beta = 1 / (2 * gamma)

        if lambda2 > 0:
            # detach就是不进行梯度下降
            z_1 = self.init_z_1.detach()
            z_2 = self.init_z_2.detach()

        # 开始梯度下降
        for k in range(K):
            if lambda1 > 0:
                y = gamma * hh + (1 - gamma) * self.propagate(edge_index, x=x)
            else:
                y = gamma * hh + (1 - gamma) * x

            if lambda2 > 0:
                x_bar = y - gamma * (inc.t() @ z_1) - gamma * (inc_2.t() @ z_2)
                z_bar_1 = z_1 + beta * (inc @ x_bar)

                if lambda3 > 0:
                    z_bar_2 = z_2 + beta * (inc_2 @ x_bar)
                    z_2 = self.L21_projection(z_bar_2, lambda_=lambda3)

                z_1 = self.L21_projection(z_bar_1, lambda_=lambda2)
                x = y - gamma * (inc.t() @ z_1) - gamma * (inc_2.t() @ z_2)
            else:
                x = y

            x = F.dropout(x, p=self.dropout, training=self.training)

        return x

    def L21_projection(self, x: Tensor, lambda_):
        """
        计算二阶正则
        :param x: 就是z_bar
        :param lambda_: lambda2，lambda3
        :return:
        """
        # 在指定维度上计算p级范数 ，dim为1表示对每行求范数
        row_norm = torch.norm(x, p=2, dim=1)
        scale = torch.clamp(row_norm, max=lambda_)
        index = row_norm > 0
        scale[index] = scale[index] / row_norm[index]
        return scale.unsqueeze(1) * x

    def message(self, x_j: Tensor, edge_weight: Tensor) -> Tensor:
        return edge_weight.view(-1, 1) * x_j

    def message_and_aggregate(self, adj_t: SparseTensor, x: Tensor) -> Tensor:
        return matmul(adj_t, x, reduce=self.aggr)

    def __repr__(self):
        return '{}(K={}, lambda1={}, lambda2={}, lambda3={})'.format(
            self.__class__.__name__, self.K, self.lambda1, self.lambda2, self.lambda3)


class Net_GCN(nn.Module):
    """
    写一个单层GCN也就是一个节点只聚合周围一阶的信息
    """

    def __init__(self, num_features, bias=True, device='cpu'):
        super(Net_GCN, self).__init__()
        self.gcn1 = nn.Linear(num_features, num_features, bias, device)

    def forward(self, x, adj):
        adj_t = adj.to_dense()
        x = torch.mm(adj_t, x)
        x = self.gcn1(x)
        e_t = torch.tanh(x)
        return e_t


class V_LSTM(nn.Module):
    """
    局部更新模块
    """

    def __init__(self, input_size, output_size, bias=True, device='cpu'):
        super(V_LSTM, self).__init__()
        self.e = nn.Linear(input_size, 3 * output_size, bias, device=device)
        self.h = nn.Linear(input_size, 3 * output_size, bias, device=device)

    def forward(self, e_t, h_t_1):
        gates = self.e(e_t) + self.h(h_t_1)
        i_t_temp, a_t_temp, o_t_temp = gates.chunk(3, 1)
        i_t = torch.sigmoid(i_t_temp)
        a_t = torch.tanh(a_t_temp)
        o_t = torch.sigmoid(o_t_temp)
        c_t = i_t * a_t
        h_t = o_t * torch.tanh(c_t)
        return h_t


class Net(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout, prop, device):
        super(Net, self).__init__()
        self.linear1 = nn.Linear(in_channels, hidden_channels, device=device)
        self.linear2 = nn.Linear(hidden_channels, out_channels, device=device)
        self.dropout = dropout
        self.device = device
        self.prop = prop
        self.gcn = Net_GCN(in_channels, device=device)
        self.feature_update = V_LSTM(in_channels, in_channels, device=device)
        self._cache_old_x_temp = None
        self._cache_adj_t = None
        self._cache_new_x_temp = None
        self._cache_unique_index = None

    def reset_parameters(self):
        self.linear1.reset_parameters()
        self.linear2.reset_parameters()

    def forward(self, data, index, old_data=None):
        h_t = None
        if index != 0:
            if self._cache_old_x_temp is None and self._cache_adj_t is None and self._cache_new_x_temp is None:
                old_x = old_data.x
                new_x = deepcopy(data.x)
                old_edge_index = old_data.edge_index
                new_edge_index = data.edge_index

                # 获取上一个时间节点的局部特征，和新插入的边
                old_x_temp, insert_edge = get_old_feature_insert_edge(old_x, old_edge_index, new_edge_index)
                old_x_temp = old_x_temp.to(self.device)
                unique_index = np.unique(insert_edge[0].cpu().numpy())
                new_x[unique_index, :] = 0
                # 获得新的此刻的节点的局部特征
                new_x_temp = data.x - new_x
                new_x_temp = new_x_temp.to(self.device)

                # 计算局部邻接矩阵
                row = insert_edge[0]
                col = insert_edge[1]
                value = torch.as_tensor(torch.ones(insert_edge.shape[1]), device=self.device)
                adj_t = SparseTensor(row=row, col=col, rowptr=None, value=value,
                                     sparse_sizes=(old_x.shape[0], old_x.shape[0]))
                adj_t = torch_sparse.fill_diag(adj_t, 1.0)
                adj_t = adj_t.to(self.device)

                self._cache_new_x_temp = new_x_temp
                self._cache_adj_t = adj_t
                self._cache_old_x_temp = old_x_temp
                self._cache_unique_index = unique_index
                # 计算交互信息
            e_t = self.gcn(self._cache_new_x_temp, self._cache_adj_t)
            h_t = self.feature_update(e_t, self._cache_old_x_temp)
        data.to(self.device)
        with torch.no_grad():
            if h_t is not None:
                data.x[self._cache_unique_index] = h_t[self._cache_unique_index]
        x = data.x
        x = x.to(self.device)
        adj_t = data.adj_t
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.linear1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.linear2(x)
        x = self.prop(x=x, edge_index=data.edge_index, adj_t=adj_t)
        return F.log_softmax(x, dim=1)


def get_model(args, data, K, device):
    prop = Prop(K=K,
                lambda1=args.lambda1,
                lambda2=args.lambda2,
                lambda3=args.lambda3,
                dropout=args.dropout,
                device=device
                )

    model = Net(in_channels=data.num_features,
                hidden_channels=args.hidden_channels,
                out_channels=args.num_classes,
                dropout=args.dropout,
                prop=prop,
                device=device
                )
    return model
