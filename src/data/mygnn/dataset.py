import os
import os.path as osp
import numpy as np
import random
import torch
from torch_geometric.data import Data
import torch_geometric.transforms as T
import numpy.lib.npyio
from torch_geometric.utils import to_scipy_sparse_matrix
from torch_sparse import SparseTensor
import model
from model import get_old_feature_insert_edge


def load_data(index=0, x=None):
    """
    :param index:
    :param x: 如果不是第一次进来就传入上一次的特征矩阵
    :return:
    """
    data = np.load("../../../data/twitch.npz")
    # data = np.load("../../../data/facebook.npz")
    # data = np.load("../../../data/deezer_europe.npz")
    # if index == 0 or x is None:
    x = data['features']
    x = torch.from_numpy(x).type(torch.float)
    y = data['target']
    # 此时的边矩阵为 边数 * 2 的矩阵，在Date中需要存放的是 2 * 边数的矩阵
    edge_index = data['edges']
    # 定义一个新增边的个数
    num_edge_insert = 2700
    # num_edge_insert = 3000
    # num_edge_insert = 7000
    # 刚开始的时候只取其中43646条边，后面的边等着变换使用
    edge_index = edge_index[0:43646 + num_edge_insert * index]
    # edge_index = edge_index[0:312000 + num_edge_insert * index]
    # edge_index = edge_index[0:115500 + num_edge_insert * index]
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
    data = split(data)
    return data


# def get_new_message(insert_edge, num_nodes, x):
#     """
#     最新时刻的关联矩阵与特征值的乘积
#     :param insert_edge: 新增的边 [2, num_edge]
#     :param num_nodes: 节点个数
#     :param x: 新增的
#     :return:
#     """
#     # 计算有向图的关联矩阵
#     inc = model.get_inc_1(insert_edge, edge_weight=None, num_nodes=num_nodes)
#     # 将有向图的关联矩阵转变成无向图的关联矩阵
#     inc.set_value_(torch.where(inc.storage.value() < 0, 1, 1).type(torch.float), layout='coo')
#     # 计算交互信息
#     e_t_main = inc.to_dense() @ x
#     return e_t_main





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
    # 文件输出
    path = "./facebook/edges/edges_t"
    print(os.getcwd())
    for i in range(1,11):
        data = np.load("../../../data/deezer_europe.npz")
        edge_index = data['edges']
        num_edge_insert = 7000
        edge_index = edge_index[0:115500 + num_edge_insert * i]
        # stri = str(i)
        # path = path + stri +".txt"
        file = open(os.getcwd()+"\\..\\deezer_europe\\edges\\edges_t"+str(i)+".txt",'w')
        for j in edge_index:
            file.write(str(j[0]))
            file.write(" ")
            file.write(str(j[1]))
            file.write("\n")
#############################################################
    # data = np.load("../../../data/deezer_europe.npz")
    # file = open(os.getcwd() + "\\..\\deezer_europe\\features\\features.txt", 'w')
    # x = data['features']
    # for i in x:
    #     for j in i:
    #         file.write(str(j))
    #         file.write(" ")
    #     file.write("\n")
    ##########################################################
    # data = np.load("../../../data/facebook.npz")
    # file = open(os.getcwd() + "\\..\\facebook\\labels\\labels.txt", 'w')
    # y = data['target']
    # for i in y:
    #     file.write(str(i))
    #     file.write(" ")

    # data = load_data(0)
    # for i in range(1, 10):
    #     old_x = data.x
    #     # 上一个时刻的边
    #     old_edge_index = data.edge_index
    #     data = load_data(i, old_x)
    #     new_edge_index = data.edge_index
    #     x, insert_edge = get_old_feature_insert_edge(old_x, old_edge_index, new_edge_index)
    #     row = insert_edge[0]
    #     col = insert_edge[1]
    #     value = torch.as_tensor(torch.ones(insert_edge.shape[1]))
    #     adj_t = SparseTensor(row=row, col=col, rowptr=None, value=value, sparse_sizes=(x.shape[0], x.shape[0]))







