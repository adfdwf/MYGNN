from matplotlib import font_manager, pyplot as plt
from sklearn.metrics import precision_recall_fscore_support

from dataset import load_data
from GCN import Net
import torch
import torch.nn.functional as F
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def get_accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    acc = float(correct / len(labels))
    return round(acc, 6)


def train(model, data):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # 使用训练集
    model.train()
    for epoch in range(500):
        out = model(data)
        loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
        acc = get_accuracy(output=out[data.train_mask], labels=data.y[data.train_mask])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return out, acc


def acc_test(model, data):
    model.eval()
    out = model(data)
    acc = get_accuracy(output=out[data.test_mask], labels=data.y[data.test_mask])
    precision, recall, f1, _ = precision_recall_fscore_support(data.y[data.test_mask].cpu().numpy(),
                                                               out[data.test_mask].argmax(dim=1).cpu().numpy(),
                                                               average='weighted')
    return acc, f1


def main():
    my_font = font_manager.FontProperties(family='MicroSoft YaHei', size=10)
    res = []
    res_f1 = []
    data = load_data(0)
    model1 = Net(data.num_features, 2, 64)
    train(model1, data)
    for i in range(1, 10):
        data = load_data(i)
        test_acc, f1 = acc_test(model1, data)
        res.append(test_acc)
        res_f1.append(f1)
        if i == 9:
            break
        loss, acc = train(model1, data)
        print(loss+"==="+acc)
    print(res)
    print(res_f1)
    plt.plot(range(1, 10), res)
    plt.title('GCN-facebook', fontproperties=my_font)
    for a, b in zip(range(1, 10), res):
        plt.text(a, b, b, ha='center', va='bottom', fontsize=11)


if __name__ == "__main__":
    main()
