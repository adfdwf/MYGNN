import pandas as pd
from torch_geometric.datasets import FacebookPagePage, DeezerEurope
import numpy as np
import torch
import random
from torch_geometric.data import Data
from torch_sparse import SparseTensor


def load_data(index):
    data = np.load("data/raw/facebook.npz")
    x = data['features']
    y = data['target']
    # 此时的边矩阵为 边数 * 2 的矩阵，在Date中需要存放的是 2 * 边数的矩阵
    edge_index = data['edges']
    # 定义一个新增边的个数
    num_edge_insert = 3000
    # 刚开始的时候只取其中43646条边，后面的边等着变换使用
    # edge_index = edge_index[0:43646 + num_edge_insert * index]
    # 将ndarray类型的数据转换成tensor类型可以直接进行转置操作
    edge_index = torch.from_numpy(edge_index).type(torch.long)
    edge_index = edge_index.t().contiguous()
    # 生成一个随机数，来让特征变换
    rate = round(random.uniform(0.1, 2), 1)
    x = rate * x
    # 将ndarray类型转变成一个张量tensor
    y = torch.from_numpy(y).type(torch.long)
    # 封装Data
    data = Data(x=x, y=y, edge_index=edge_index)
    # 将边的表示形式转变到用稀疏矩阵存储邻接矩阵
    # adj_t = to_scipy_sparse_matrix(data.edge_index)
    row = edge_index[0]
    col = edge_index[1]
    value = torch.as_tensor(torch.ones(edge_index.shape[1]))
    adj_t = SparseTensor(row=row, col=col, rowptr=None, value=value, sparse_sizes=(x.shape[0], x.shape[0]))
    data.adj_t = adj_t
    return data


if __name__ == "__main__":
    dataset = DeezerEurope(root='data')

    result1=[]
    zhongxin1=[]
    145*145*200



