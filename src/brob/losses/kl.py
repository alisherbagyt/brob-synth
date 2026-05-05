import torch

def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Standard VAE KL Divergence loss."""
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())