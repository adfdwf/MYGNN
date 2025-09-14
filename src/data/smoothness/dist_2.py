import torch
from torch import Tensor

from dataset import load_data


def compute_smooth(x: Tensor):
    torch.cuda.empty_cache()
    x_dis = torch.sqrt(torch.mm(x, x.t()).diag()).reshape(x.shape[0], -1)
    x = x / x_dis
    diff = torch.cdist(x, x, p=2)
    smooth_feature = torch.sum(diff)

    return smooth_feature/(x.shape[0]*(x.shape[0]-1))


if __name__ == "__main__":
    data = load_data()
    result = compute_smooth(data.x)
