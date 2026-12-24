import torch
from torch import nn


class DiffusionPrior(nn.Module):
    """A diffusion model used as a prior for reconstruction.
    This is a simplified version, often a pre-trained model is used.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, t):
        return self.model(x, t)


def score_based_denoising_step(x, t, diffusion_prior, data_consistency_fn):
    """Performs one step of score-based denoising with data consistency.

    Args:
        x (torch.Tensor): The current estimate of the image.
        t (torch.Tensor): The current timestep.
        diffusion_prior (nn.Module): The diffusion model prior.
        data_consistency_fn (callable): A function to enforce data consistency.

    Returns:
        torch.Tensor: The updated image estimate.

    """
    # Denoising step using the diffusion prior
    with torch.no_grad():
        denoised_x = diffusion_prior(x, t)

    # Data consistency step
    x_dc = data_consistency_fn(denoised_x)

    return x_dc


class PnPReconstruction:
    """Plug-and-Play (PnP) reconstruction using a diffusion prior."""

    def __init__(self, diffusion_prior, data_consistency_fn, num_steps=10):
        self.diffusion_prior = diffusion_prior
        self.data_consistency_fn = data_consistency_fn
        self.num_steps = num_steps

    def reconstruct(self, initial_image, timesteps):
        """Performs the full PnP reconstruction.

        Args:
            initial_image (torch.Tensor): The initial (e.g., zero-filled) image.
            timesteps (list or torch.Tensor): The timesteps for the diffusion process.

        Returns:
            torch.Tensor: The reconstructed image.

        """
        x = initial_image
        for t in timesteps:
            x = score_based_denoising_step(
                x,
                t,
                self.diffusion_prior,
                self.data_consistency_fn,
            )
        return x
