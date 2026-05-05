import torch
import torch.nn.functional as F

def reconstruction_loss(real: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """L1 loss provides sharper images than L2 for depth/range tasks."""
    return F.l1_loss(recon, real)