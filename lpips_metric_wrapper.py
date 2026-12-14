"""
Learned Perceptual Image Patch Similarity (LPIPS) metric.

LPIPS measures perceptual distance between two images.
Lower values indicate greater perceptual similarity.

Reference: Zhang et al., "The Unreasonable Effectiveness of Deep Features
as a Perceptual Metric", CVPR 2018.

The `lpips` package is required: pip install lpips
"""

import torch
import torch.nn as nn

try:
    import lpips as _lpips
    _LPIPS_AVAILABLE = True
except ImportError:
    _LPIPS_AVAILABLE = False


def create_lpips_model(net: str = 'vgg', device: str = 'cuda') -> '_lpips.LPIPS':
    """
    Create a pretrained LPIPS model.

    Args:
        net: backbone network ('vgg', 'alex', or 'squeeze')
        device: device to place model on

    Returns:
        LPIPS model in eval mode
    """
    if not _LPIPS_AVAILABLE:
        raise ImportError(
            "lpips package not installed. Run: pip install lpips"
        )
    model = _lpips.LPIPS(net=net).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def compute_lpips(pred: torch.Tensor, target: torch.Tensor,
                  lpips_model: '_lpips.LPIPS') -> float:
    """
    Compute LPIPS distance between pred and target.

    NOTE: Input tensors are expected in [0, 1] range.
    Internally converted to [-1, 1] for LPIPS.

    Args:
        pred: (C, H, W) or (1, C, H, W) tensor in [0, 1]
        target: same shape as pred, in [0, 1]
        lpips_model: pre-created LPIPS model (use create_lpips_model)

    Returns:
        LPIPS distance (lower = more similar)
    """
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
    if target.dim() == 3:
        target = target.unsqueeze(0)

    pred_n = pred * 2.0 - 1.0
    target_n = target * 2.0 - 1.0

    with torch.no_grad():
        dist = lpips_model(pred_n, target_n)

    return dist.item()


class LPIPSMetric(nn.Module):
    """
    Module wrapper for LPIPS computation.

    Usage:
        lpips_model = create_lpips_model(net='vgg', device='cuda')
        metric = LPIPSMetric(lpips_model)
        value = metric(pred, target)  # returns scalar tensor
    """

    def __init__(self, lpips_model: '_lpips.LPIPS'):
        super().__init__()
        self.lpips_model = lpips_model

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.dim() == 3:
            pred = pred.unsqueeze(0)
        if target.dim() == 3:
            target = target.unsqueeze(0)

        pred_n = pred * 2.0 - 1.0
        target_n = target * 2.0 - 1.0

        with torch.no_grad():
            dist = self.lpips_model(pred_n, target_n)

        return dist.squeeze()
