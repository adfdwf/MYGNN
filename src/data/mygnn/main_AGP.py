import time

import torch
from dataset import load_data
from AGP import GnnAGP
import torch.nn.functional as F
from train import get_accuracy
from sklearn.metrics import precision_recall_fscore_support
import os


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    result = []
    res_f1 = []
    old_data = None
    data = load_data(0).to(device)
    for index in range(10):
        if index == 0:
            data = data
        else:
            data = load_data(index, old_data.x).to(device)
        print(data)
        if index > 0:
            test_acc, f1 = test(model, data)
        if index > 0:
            test_acc = round(test_acc, 3)
            print(f"在第{index + 1}张图上的预测：{test_acc}")
            print(f"在第{index + 1}张图上的f1：{f1}")
            result.append(test_acc)
            res_f1.append(f1)
        if index == 9:
            break
        model = GnnAGP(data.num_features, 4, 64, 2, 0.1, True).to(device)
        print(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        for epoch in range(500):
            loss, train_acc = train(model, data, optimizer)
            if epoch % 100 == 0:
                print(f"在第{index + 1}张图上训练，第{epoch}次的结果: (loss:{loss},acc:{train_acc})")
        old_data = data
    print(result)
    print(res_f1)
    return result, res_f1


def train(model, data, optimizer):
    model.train()
    optimizer.zero_grad()
    out = model(data.x)
    loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
    acc = get_accuracy(output=out[data.train_mask], labels=data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss, acc


@torch.no_grad()
def test(model, data):
    model.eval()
    out = model(data.x)
    acc = get_accuracy(output=out[data.test_mask], labels=data.y[data.test_mask])
    precision, recall, f1, _ = precision_recall_fscore_support(data.y[data.test_mask].cpu().numpy(),
                                                               out[data.test_mask].argmax(dim=1).cpu().numpy(),
                                                               average='weighted')
    return acc, f1


if __name__ == "__main__":
    for i in range(5):
        result, res_f1 = main()
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(BASE_DIR, "AGP_log.txt")
        file = open(path, "a")
        current_time = time.strftime("%m-%d %H:%M:%S")
        file.write(str(current_time) + ": acc:" + str(result) + "\n")
        file.write("F1" + str(res_f1) + "\n")
        file.close()
