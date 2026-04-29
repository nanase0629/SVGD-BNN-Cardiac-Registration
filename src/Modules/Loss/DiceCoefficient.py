import torch
import numpy as np


class DiceCoefficient(torch.nn.Module):
    def __init__(self):
        super(DiceCoefficient, self).__init__()

    def forward(self, segment1, segment2):
        batch = segment1.size()[0]
        segment1 = segment1.view(batch, -1).float()
        segment2 = segment2.view(batch, -1).float()
        intersection = torch.sum(segment1 * segment2, 1)
        return 2 * intersection / (torch.sum(segment1, 1) + torch.sum(
            segment2, 1) + np.finfo(float).eps)  # np.finfo(float).eps is a very small nonnegative value.


class DiceCoefficientAll(torch.nn.Module):
    '''[CLASS]
        if the segment consists of multi components(e.g. Rv, Lv, etc.),
        DiceCoefficientAll calculates the DICE of every component separately, 
        and calculates the DICE of the DICE of every component. 
    '''
    def __init__(self) -> None:
        super(DiceCoefficientAll, self).__init__()
        self.dice = DiceCoefficient()

    def forward(self, segment1, segment2):
        labels = torch.unique(segment1)
        res = []
        for l in labels:
            if l != 0:
                res.append(self.dice(segment1 == l, segment2 == l))
        res = torch.cat(res)
        res[res != res] = 0
        non_zero = res > 0
        mean = res.sum() / non_zero.sum()
        return mean if mean == mean else torch.Tensor(0)
