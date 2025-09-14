from math import sqrt

from torch_geometric.utils import degree
import torch
from dataset import load_data
from matplotlib import pyplot as plt
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def get_K(edge_index, num_nodes, origin_edge_index):
    """
    按照增加的边数计算在线学习的阶数
    :param edge_index: 邻接矩阵
    :return:
    """
    origin_deg = degree(origin_edge_index[0])
    # origin_sig_deg = torch.arctan(origin_deg)
    # origin_sum = origin_sig_deg.sum()
    # origin_bar = float(origin_sum / num_nodes)
    deg = degree(edge_index[0])
    # sig_deg = torch.arctan(deg)
    # sum_deg = sig_deg.sum()
    # sum_deg_bar = float(sum_deg / num_nodes)
    # D_value = (sum_deg_bar / origin_bar)
    # int(1.732 * 0.007 * D_value) # twitch
    # 1.14
    # return int(1.732*0.653*D_value) # deezereurope
    # return int(1.732*1.66*D_value) # facebook
    origin_edge_num = origin_edge_index.shape[1]
    origin_k_bar = origin_edge_num / num_nodes
    origin_differ = origin_deg - origin_k_bar
    origin_sigma_2 = (origin_differ.t() * origin_differ).sum() / num_nodes
    origin_sigma = sqrt(origin_sigma_2)
    origin_SD = origin_sigma / origin_k_bar


    edge_num = edge_index.shape[1]
    k_bar = edge_num / num_nodes
    differ = deg - k_bar
    sigma_2 = (differ.t() * differ).sum() / num_nodes
    sigma = sqrt(sigma_2)
    SD = sigma / k_bar

    # sparse = 2 * edge_num / (num_nodes * (num_nodes - 1))
    D_value = origin_SD - SD

    # result = torch.tensor(sparse * D_value)
    # result = torch.arctan(result)


    # return int(2.7182 * 1.2 * D_value)
    # return int(2.7182 * 6 * D_value)
    return int(2.7182 * 30 * D_value)


    # return int(2.7182 * 13 * D_value)
    # return D_value
    # return int(2.7182 * 0.2 * sparse * D_value)
    # return int(D_value)
 # 求出新图老图每个节点的度
 #    old = degree(origin_edge_index[0])
 #    new = degree(edge_index[0])
 #    tt = new - old
 #    t = torch.exp(tt)/torch.exp(old)
 #    p = t*(origin_edge_index[0].size()[0]/len(old))  #稀疏程度
 #    q = torch.atan(p)/(3.1415926/2) #归一化
 #    r = torch.sum(q).item()/len(old)
 #    # K =r*2.7182*5
 #    K =r*1.732*5
 #    return int(K)


if __name__ == "__main__":
    # x = torch.tensor([[2, 2, 0, 1], [0, 0, 2, 1], [2, 1, 1, 0], [1, 2, 2, 1], [1, 1, 0, 1]], dtype=float)
    # edge_index = torch.tensor([[0, 2, 0, 4, 1, 4, 1, 3, 2, 3, 3, 4],
    #                            [2, 0, 4, 0, 4, 1, 3, 1, 3, 2, 4, 3]])
    # get_K(edge_index, 5)
    result = []
    data = load_data(0)
    origin_edge_index = data.edge_index
    for i in range(0, 10):
        data = load_data(index=i)
        deg = get_K(data.edge_index, data.x.shape[0], origin_edge_index)
        result.append(deg)
    plt.plot(range(10), result)
    for a, b in zip(range(10), result):
        plt.text(a, b, b, ha='center', va='bottom', fontsize=12)
    plt.show()
