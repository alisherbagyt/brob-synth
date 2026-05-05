import torch


def gradient_penalty(critic, real, fake, cond, device):
    """
    Computes the WGAN-GP gradient penalty.
    MUST run in fp32.
    """
    B = real.size(0)
    eps = torch.rand(B, 1, 1, 1, device=device)

    # Interpolate between real and fake
    interp = (eps * real + (1 - eps) * fake).requires_grad_(True)

    # Get critic scores
    score = critic(interp, cond)

    # Compute gradients w.r.t interpolated image
    grads = torch.autograd.grad(
        outputs=score,
        inputs=interp,
        grad_outputs=torch.ones_like(score),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    grads = grads.view(B, -1)
    penalty = ((grads.norm(2, dim=1) - 1) ** 2).mean()
    return penalty