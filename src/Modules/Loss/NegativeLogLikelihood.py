import torch
import torch.nn as nn
import torch.distributions as dist


class NegativeLogLikelihoodMetric(nn.Module):
    """Negative Log-Likelihood Metric for probabilistic models

    Args:
        reduction (str): Specifies the reduction to apply to the output:
            'none' | 'mean' | 'sum'. 'none': no reduction will be applied,
            'mean': the sum of the output will be divided by the number of
            elements in the output, 'sum': the output will be summed.
    """

    def __init__(self, reduction='mean'):
        super(NegativeLogLikelihoodMetric, self).__init__()
        self.reduction = reduction

    def forward(self, pred_dist, target):
        """Compute negative log-likelihood

        Args:
            pred_dist (torch.distributions.Distribution): Predicted probability distribution
            target (torch.Tensor): Target values

        Returns:
            torch.Tensor: Negative log-likelihood value(s)
        """
        nll = -pred_dist.log_prob(target)

        if self.reduction == 'mean':
            return nll.mean()
        elif self.reduction == 'sum':
            return nll.sum()
        else:  # 'none'
            return nll


class NegativeLogLikelihoodLoss(nn.Module):
    """Negative Log-Likelihood Loss for probabilistic models

    This version is optimized for training, with additional options for weighting.
    """

    def __init__(self, reduction='mean', weight=None):
        super(NegativeLogLikelihoodLoss, self).__init__()
        self.reduction = reduction
        self.register_buffer('weight', weight)

    def forward(self, pred_dist, target):
        """Compute negative log-likelihood loss

        Args:
            pred_dist (torch.distributions.Distribution): Predicted probability distribution
            target (torch.Tensor): Target values

        Returns:
            torch.Tensor: Negative log-likelihood loss
        """
        nll = -pred_dist.log_prob(target)

        if self.weight is not None:
            nll = nll * self.weight

        if self.reduction == 'mean':
            return nll.mean()
        elif self.reduction == 'sum':
            return nll.sum()
        else:  # 'none'
            return nll


class GaussianNLL(nn.Module):
    """Gaussian Negative Log-Likelihood for regression tasks

    Computes NLL when predictions are Gaussian distributions parameterized
    by mean and variance.
    """

    def __init__(self, reduction='mean', eps=1e-6):
        super(GaussianNLL, self).__init__()
        self.reduction = reduction
        self.eps = eps

    def forward(self, mean, var, target):
        """Compute Gaussian NLL

        Args:
            mean (torch.Tensor): Predicted mean values
            var (torch.Tensor): Predicted variance values
            target (torch.Tensor): Target values

        Returns:
            torch.Tensor: Gaussian negative log-likelihood
        """
        # Ensure variance is positive
        var = var + self.eps

        # Create Gaussian distribution
        pred_dist = dist.Normal(mean, torch.sqrt(var))
        nll = -pred_dist.log_prob(target)

        if self.reduction == 'mean':
            return nll.mean()
        elif self.reduction == 'sum':
            return nll.sum()
        else:  # 'none'
            return nll