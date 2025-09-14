import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support


def train(model, data, optimizer, index, old_data, K):
    model.train()
    optimizer.zero_grad()
    out = model(data=data, old_data=old_data, index=index, n=K)
    loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
    acc = get_accuracy(output=out[data.train_mask], labels=data.y[data.train_mask])
    # precision, recall, f1, _ = precision_recall_fscore_support(labels, pred, average='weighted')
    loss.backward()
    optimizer.step()
    return loss.item(), acc


@torch.no_grad()
def test(model, data, index, old_data):
    model.eval()
    out = model(data, index, old_data)
    acc = get_accuracy(output=out[data.test_mask], labels=data.y[data.test_mask])
    precision, recall, f1, _ = precision_recall_fscore_support(data.y[data.test_mask].cpu().numpy(),
                                                               out[data.test_mask].argmax(dim=1).cpu().numpy(),
                                                               average='weighted')
    return acc, f1


def get_accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    acc = float(correct / len(labels))
    return round(acc, 6)
