import torch.nn.functional as F
import torch
import argparse

from matplotlib import pyplot as plt
from matplotlib import font_manager

from data.smoothness.model.ChebNet_model import ChebNet
from data.smoothness.model.ClusterGCN_model import ClusterGCN
from data.smoothness.model.GraphSAGE_model import GraphSAGE
from data.smoothness.model.IncepGCN_model import IncepGCNNet
from data.smoothness.model.appnp_model import AppNPNet
from data.smoothness.model.jknet import JKNetConcat
from data.smoothness.model.myGNN import get_model
from data.smoothness.model.tagcn_model import TAGCNNet
from dataset import load_data
from data.smoothness.model.gcn_model import GCN
from data.smoothness.model.SGC_model import SGC
from dist_2 import compute_smooth


def train(model, data, optimizer, epoch):
    model.train()
    optimizer.zero_grad()
    out = model(data, epoch)
    loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
    acc = get_accuracy(output=out[data.train_mask], labels=data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item(), acc, out


def test(model, data):
    model.eval()
    out = model(data, 1)
    acc = get_accuracy(output=out[data.test_mask], labels=data.y[data.test_mask])
    return acc


def get_accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    acc = float(correct / len(labels))
    return round(acc, 6)


def main_GCN():
    results = []
    acc = []
    for i in range(2, 12):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        data = load_data().to(device)
        model = GCN(data.num_features, 4, 64, i, device)
        print(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(200):
            loss, train_acc, out = train(model, data, optimizer, epoch)

            if epoch == 199:
                test_acc = test(model, data)
                acc.append(round(test_acc, 3))
                print(round(test_acc, 3))
                result = compute_smooth(out)
                print(result)
                results.append(float(result))
                break
            print(f"{i}层GCN的第{epoch}次的结果: (loss:{loss},acc:{train_acc})")
    print(results)
    print(acc)
    my_font = font_manager.FontProperties(family='MicroSoft YaHei', size=10)
    plt.plot(range(2, 12), results, color="b")
    for a, b in zip(range(2, 12), results):
        plt.text(a, b, b, ha='center', va='bottom', fontsize=11)
    plt.title(f"GCN不同层数平滑度结果", fontproperties=my_font)
    plt.show()


def main_APPNP():
    results = []
    acc = []
    for i in range(2, 12):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        data = load_data().to(device)
        model = AppNPNet(data.num_features, 64, 4, i, 0.1, 0.5, device)
        print(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(200):
            loss, train_acc, out = train(model, data, optimizer, epoch)

            if epoch == 199:
                test_acc = test(model, data)
                acc.append(round(test_acc, 3))
                print(round(test_acc, 3))
                result = compute_smooth(out)
                print(result)
                results.append(float(result))
                break
            print(f"{i}层GCN的第{epoch}次的结果: (loss:{loss},acc:{train_acc})")
    print(results)
    print(acc)
    my_font = font_manager.FontProperties(family='MicroSoft YaHei', size=10)
    plt.plot(range(2, 12), results, color="b")
    for a, b in zip(range(2, 12), results):
        plt.text(a, b, b, ha='center', va='bottom', fontsize=11)
    plt.title(f"GCN不同层数平滑度结果", fontproperties=my_font)
    plt.show()


def main_SGC():
    results = []
    acc = []
    for i in range(2, 12):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        data = load_data().to(device)
        model = SGC(data.num_features, 4, i, device, 64)
        print(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(200):
            loss, train_acc, out = train(model, data, optimizer, epoch)

            if epoch == 199:
                test_acc = test(model, data)
                acc.append(round(test_acc, 3))
                print(round(test_acc, 3))
                result = compute_smooth(out)
                print(result)
                results.append(float(result))
                break
            print(f"{i}层GCN的第{epoch}次的结果: (loss:{loss},acc:{train_acc})")
    print(results)
    print(acc)
    my_font = font_manager.FontProperties(family='MicroSoft YaHei', size=10)
    plt.plot(range(2, 12), results, color="b")
    for a, b in zip(range(2, 12), results):
        plt.text(a, b, b, ha='center', va='bottom', fontsize=11)
    plt.title(f"GCN不同层数平滑度结果", fontproperties=my_font)
    plt.show()


def main_TAGCN():
    results = []
    acc = []
    for i in range(2, 13):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        data = load_data().to(device)
        model = TAGCNNet(data.num_features, 64, 4, i, device)
        print(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(100):
            loss, train_acc, out = train(model, data, optimizer, epoch)

            if epoch == 99:
                test_acc = test(model, data)
                acc.append(round(test_acc, 3))
                print(round(test_acc, 3))
                result = compute_smooth(out)
                print(result)
                results.append(float(result))
                break
            print(f"{i}层GCN的第{epoch}次的结果: (loss:{loss},acc:{train_acc})")
    print(results)
    print(acc)
    my_font = font_manager.FontProperties(family='MicroSoft YaHei', size=10)
    plt.plot(range(2, 13), results, color="b")
    for a, b in zip(range(2, 13), results):
        plt.text(a, b, b, ha='center', va='bottom', fontsize=11)
    plt.title(f"GCN不同层数平滑度结果", fontproperties=my_font)
    plt.show()


def main_JKNET():
    results = []
    acc = []
    for i in range(3, 12):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        data = load_data().to(device)
        model = JKNetConcat(data.num_features, 2, i, device=device)
        print(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(200):
            loss, train_acc, out = train(model, data, optimizer, epoch)

            if epoch == 199:
                test_acc = test(model, data)
                acc.append(round(test_acc, 3))
                print(round(test_acc, 3))
                result = compute_smooth(out)
                print(result)
                results.append(float(result))
                break
            print(f"{i}层GCN的第{epoch}次的结果: (loss:{loss},acc:{train_acc})")
    print(results)
    print(acc)
    my_font = font_manager.FontProperties(family='MicroSoft YaHei', size=10)
    plt.plot(range(2, 12), results, color="b")
    for a, b in zip(range(2, 12), results):
        plt.text(a, b, b, ha='center', va='bottom', fontsize=11)
    plt.title(f"GCN不同层数平滑度结果", fontproperties=my_font)
    plt.show()



def main_IncepGCN():
    results = []
    acc = []
    for i in range(3, 12):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        data = load_data().to(device)
        model = IncepGCNNet(data.num_features,64, 2, i,2, device=device)
        print(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(200):
            loss, train_acc, out = train(model, data, optimizer, epoch)

            if epoch == 199:
                test_acc = test(model, data)
                acc.append(round(test_acc, 3))
                print(round(test_acc, 3))
                result = compute_smooth(out)
                print(result)
                results.append(float(result))
                break
            print(f"{i}层GCN的第{epoch}次的结果: (loss:{loss},acc:{train_acc})")
    print(results)
    print(acc)
    my_font = font_manager.FontProperties(family='MicroSoft YaHei', size=10)
    plt.plot(range(2, 12), results, color="b")
    for a, b in zip(range(2, 12), results):
        plt.text(a, b, b, ha='center', va='bottom', fontsize=11)
    plt.title(f"GCN不同层数平滑度结果", fontproperties=my_font)
    plt.show()


def main_ClusterGCN():
    results = []
    acc = []
    for i in range(2, 12):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        data = load_data().to(device)
        model = ClusterGCN(data.num_features, 64, 2, i, device=device)
        print(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(200):
            loss, train_acc, out = train(model, data, optimizer, epoch)

            if epoch == 199:
                test_acc = test(model, data)
                acc.append(round(test_acc, 3))
                print(round(test_acc, 3))
                result = compute_smooth(out)
                print(result)
                results.append(float(result))
                break
            print(f"{i}层GCN的第{epoch}次的结果: (loss:{loss},acc:{train_acc})")
    print(results)
    print(acc)
    my_font = font_manager.FontProperties(family='MicroSoft YaHei', size=10)
    plt.plot(range(2, 12), results, color="b")
    for a, b in zip(range(2, 12), results):
        plt.text(a, b, b, ha='center', va='bottom', fontsize=11)
    plt.title(f"GCN不同层数平滑度结果", fontproperties=my_font)
    plt.show()


def main_GraphSAGE():
    results = []
    acc = []
    for i in range(2, 12):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        data = load_data().to(device)
        model = GraphSAGE(data.num_features, 64, 4, i, device=device)
        print(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(50):
            loss, train_acc, out = train(model, data, optimizer, epoch)

            if epoch == 49:
                test_acc = test(model, data)
                acc.append(round(test_acc, 3))
                print(round(test_acc, 3))
                result = compute_smooth(out)
                print(result)
                results.append(float(result))
                break
            print(f"{i}层GCN的第{epoch}次的结果: (loss:{loss},acc:{train_acc})")
    print(results)
    print(acc)
    my_font = font_manager.FontProperties(family='MicroSoft YaHei', size=10)
    plt.plot(range(2, 12), results, color="b")
    for a, b in zip(range(2, 12), results):
        plt.text(a, b, b, ha='center', va='bottom', fontsize=11)
    plt.title(f"GCN不同层数平滑度结果", fontproperties=my_font)
    plt.show()


def main_ChebNet():
    results = []
    acc = []
    for i in range(2, 12):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        data = load_data().to(device)
        model = ChebNet(data.num_features, 64, 2, i, 2, device=device)
        print(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(200):
            loss, train_acc, out = train(model, data, optimizer, epoch)

            if epoch == 199:
                test_acc = test(model, data)
                acc.append(round(test_acc, 3))
                print(round(test_acc, 3))
                result = compute_smooth(out)
                print(result)
                results.append(float(result))
                break
            print(f"{i}层GCN的第{epoch}次的结果: (loss:{loss},acc:{train_acc})")
    print(results)
    print(acc)
    my_font = font_manager.FontProperties(family='MicroSoft YaHei', size=10)
    plt.plot(range(2, 12), results, color="b")
    for a, b in zip(range(2, 12), results):
        plt.text(a, b, b, ha='center', va='bottom', fontsize=11)
    plt.title(f"GCN不同层数平滑度结果", fontproperties=my_font)
    plt.show()



def main_myGNN():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--lambda1', type=float, default=3)
    parser.add_argument('--lambda2', type=float, default=0)
    parser.add_argument('--lambda3', type=float, default=0)
    parser.add_argument('--hidden_channels', type=int, default=64)
    parser.add_argument('--num_classes', type=int, default=4)
    args = parser.parse_args()
    results = []
    acc = []
    for i in range(2, 13):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        data = load_data().to(device)
        model = get_model(args, data, i, device)
        print(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(200):
            loss, train_acc, out = train(model, data, optimizer, epoch)

            if epoch == 199:
                test_acc = test(model, data)
                acc.append(round(test_acc, 3))
                print(round(test_acc, 3))
                result = compute_smooth(out)
                print(result)
                results.append(float(result))
                break
            print(f"{i}次梯度下降的第{epoch}次的结果: (loss:{loss},acc:{train_acc})")
    print(results)
    print(acc)
    my_font = font_manager.FontProperties(family='MicroSoft YaHei', size=10)
    plt.plot(range(2, 12), results, color="b")
    for a, b in zip(range(2, 12), results):
        plt.text(a, b, b, ha='center', va='bottom', fontsize=11)
    plt.title(f"myGNN次梯度下降平滑度结果", fontproperties=my_font)
    plt.show()


if __name__ == "__main__":
    # main_myGNN()
    # main_GCN()
    # main_SGC()
    # main_APPNP()
    # main_JKNET()
    main_TAGCN()
    # main_IncepGCN()
    # main_ClusterGCN()
    # main_GraphSAGE()
    # main_ChebNet()