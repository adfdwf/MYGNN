import time

import torch
import random
import argparse
from torch_geometric.data import Data
from dataset import load_data
from model import get_model
from train import train, test
from matplotlib import pyplot as plt
from matplotlib import font_manager
import numpy as np
import os

from utils import get_K


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=0.005)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--lambda1', type=float, default=3)
    parser.add_argument('--lambda2', type=float, default=3)
    parser.add_argument('--lambda3', type=float, default=0.1)
    parser.add_argument('--hidden_channels', type=int, default=64)
    parser.add_argument('--L21', type=bool, default=True)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--K', type=int, default=5)
    args = parser.parse_args()
    return args


def main(i):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    args = parse_args()
    print(args)
    old_data = None
    result = []
    res_k = []
    res_f1 = []
    data = load_data(0).to(device)
    origin_edge_index = data.edge_index
    for index in range(args.graph):
        if index == 0:
            data = data
        else:
            data = load_data(index, old_data.x).to(device)
        K = get_K(data.edge_index, data.x.shape[0], origin_edge_index)
        if K == 0:
            K = 1
        elif K > 3:
            K = 3
        K = 1
        res_k.append(K)
        print("Data:", data)

        # 在新图上做测试
        if index > 0:
            if index == 1:
                test_acc, f1 = test(model, data, 0, old_data)
            else:
                test_acc, f1 = test(model, data, index, old_data)
        # 保存测试结果
        if index > 0:
            test_acc = round(test_acc, 3)
            print(f"在第{index + 1}张图上的预测：{test_acc}")
            print(f"在第{index + 1}张图上的f1：{f1}")
            result.append(test_acc)
            res_f1.append(f1)

        if index == args.graph - 1:
            break
        model = get_model(args, data, args.K, device)
        print(model)
        # 初始化网络参数
        # model.reset_parameters()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        # 记录开始训练时间
        t_start = time.perf_counter()
        result_loss = []
        result_acc = []

        # 在这个新图上做过测试，然后在训练
        for epoch in range(args.epochs):
            # 记录当前是第几次训练
            args.current_epoch = epoch
            loss, train_acc = train(model, data, optimizer, index, old_data, K)
            if epoch % 100 == 0:
                print(f"在第{index + 1}张图上训练，第{epoch}次的结果: (loss:{loss},acc:{train_acc})")

        old_data = data
        t_end = time.perf_counter()
        print("用时%s：" % str(t_end - t_start))
    print(result)
    print(res_k)
    print(res_f1)
    my_font = font_manager.FontProperties(family='MicroSoft YaHei', size=10)
    plt.plot(range(1, args.graph), result, color="b")
    for a, b in zip(range(1, args.graph), result):
        plt.text(a, b, b, ha='center', va='bottom', fontsize=11)
    plt.title(f"第{i + 1}次的训练结果", fontproperties=my_font)
    plt.show()
    return result, res_f1


if __name__ == "__main__":
    result_bar = []
    for i in range(10):
        result, res_f1 = main(i)
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(BASE_DIR, "log.txt")
        file = open(path, "a")
        current_time = time.strftime("%m-%d %H:%M:%S")
        file.write(str(current_time) + ": acc:" + str(result) + "\n")
        file.write("F1" + str(res_f1) + "\n")
        file.close()
        result_bar.append(result)
    bar = np.zeros(9)
    for i in range(10):
        bar += np.array(result_bar[i])
    bar = bar / 5
    my_font = font_manager.FontProperties(family='MicroSoft YaHei', size=10)
    plt.plot(range(1, 10), bar)
    for a, b in zip(range(1, 10), bar):
        plt.text(a, b, b, ha='center', va='bottom', fontsize=11)
    plt.title(f"五次的平均结果", fontproperties=my_font)
    plt.show()
