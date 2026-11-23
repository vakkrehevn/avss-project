import torch


def pit(scores):
    direct = scores[:, [0, 1], [0, 1]]
    swapped = scores[:, [1, 0], [0, 1]]
    change = swapped.sum(-1) > direct.sum(-1)
    selected = torch.where(change[:, None], swapped, direct)
    permutation = torch.stack((change, ~change), dim=1).long()
    return selected, permutation


def reorder_sources(predictions, permutation):
    return torch.take_along_dim(predictions, permutation[:, :, None], dim=1)