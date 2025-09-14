import random

import torch
import numpy as np
from torch_geometric.data import Data



def load_data(index):
    dataset = np.load('./twitch.npz')
    # dataset = np.load('./facebook.npz')
    # dataset = np.load('./github.npz')
    x = dataset['features']
    y = dataset['target']
    edge_index = dataset['edges']
    # 修改节点特征
    rate = round(random.uniform(0.1, 2), 1)
    x = rate * x
    x = torch.from_numpy(x).to(torch.float)
    y = torch.from_numpy(y).to(torch.long)
    # 修改边,每次增加3000条边，共10次
    # 表示刚开始使用43647条边然后要添加的边已经准备好 只有通过3000乘上时间t得到该时刻的边
    # edge_index = edge_index[0:312000 + 3000 * index]
    edge_index = edge_index[0:43646 + 2700 * index]
    edge_index = torch.from_numpy(edge_index).to(torch.long)
    edge_index = edge_index.t().contiguous()

    data = Data(x=x, y=y, edge_index=edge_index)
    data = split(data)
    return data




#划分测试集与训练集
def split(data):
    train_ind = []  #训练的
    test_ind = []   #测试的
    for i in range(data.num_nodes):
        if(i>int(data.num_nodes*0.7)):
            train_ind.append(False)
            test_ind.append(True)
        else:
            train_ind.append(True)
            test_ind.append(False)
    # 标记那些数据是训练集那些数据是验证集那些是测试集
    data.train_mask = torch.BoolTensor(train_ind)
    data.test_mask = torch.BoolTensor(test_ind)
    return data