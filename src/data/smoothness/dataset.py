import numpy as np
import torch
import random
from torch_geometric.data import Data
from torch_sparse import SparseTensor


def load_data():
    # data = np.load("../../../data/twitch.npz")
    # data = np.load("../../../data/deezer_europe.npz")
    data = np.load("../../../data/facebook.npz")
    x = data['features']
    x = torch.from_numpy(x).type(torch.float)
    y = data['target']
    edge_index = data['edges']
    edge_index = torch.from_numpy(edge_index).type(torch.long)
    edge_index = edge_index.t().contiguous()
    y = torch.from_numpy(y).type(torch.long)
    data = Data(x=x, y=y, edge_index=edge_index)
    row = edge_index[0]
    col = edge_index[1]
    value = torch.as_tensor(torch.ones(edge_index.shape[1]))
    adj_t = SparseTensor(row=row, col=col, rowptr=None, value=value, sparse_sizes=(x.shape[0], x.shape[0]))
    data.adj_t = adj_t
    data = split(data)
    return data



def split(data):
    train_ind = []  # 训练的
    test_ind = []  # 测试的
    for i in range(data.num_nodes):
        if (i > int(data.num_nodes * 0.7)):
            train_ind.append(False)
            test_ind.append(True)
        else:
            train_ind.append(True)
            test_ind.append(False)
    # 标记那些数据是训练集那些数据是验证集那些是测试集
    data.train_mask = torch.BoolTensor(train_ind)
    data.test_mask = torch.BoolTensor(test_ind)
    return data


if __name__ == "__main__":
    load_data()







