import torch
from torch.distributions.laplace import Laplace

from spectramr.core.compute_device import resolve_torch_device

from .base_diffusion import Diffusion


class LaplaceDiffusion(Diffusion):
    """Implements a diffusion process using Laplace noise instead of Gaussian noise.
    The Laplace distribution has heavier tails than the Gaussian distribution,
    which can sometimes be beneficial for modeling sharp features in images.
    """

    def __init__(
        self,
        timesteps: int = 1000,
        beta_schedule: str = "linear",
        device: str = None,
    ):
        # The accelerated-run contract picks the device; CPU only when the caller asks for it.
        device = resolve_torch_device(None if device is None else str(device), pipeline="train", source="LaplaceDiffusion(device=)").device
        super().__init__(timesteps, beta_schedule, device)
        # For a standard Laplace distribution with mean 0 and variance 1,
        # the scale parameter 'b' must be 1/sqrt(2).
        # Variance = 2 * scale^2. So, 1 = 2 * scale^2 => scale = 1/sqrt(2).
        scale_tensor = torch.tensor(2.0, device=device)
        self.laplace_scale = 1.0 / torch.sqrt(scale_tensor)

    def q_sample(self, x_start, t, noise=None):
        """Forward process: add standardized Laplace noise to the image."""
        if noise is None:
            # Create a Laplace distribution with loc=0 and scale=1/sqrt(2)
            # for unit variance
            laplace_dist = Laplace(
                torch.tensor(0.0, device=x_start.device),
                self.laplace_scale.to(x_start.device),
            )
            noise = laplace_dist.sample(x_start.shape)

        # Use the standard DDPM noising formula, but with our Laplace noise
        sqrt_alphas_cumprod_t = self._extract(
            self.sqrt_alphas_cumprod,
            t,
            x_start.shape,
        )
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod,
            t,
            x_start.shape,
        )

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_losses(self, denoise_model, x_start, t, noise=None, loss_type: str = "l1"):
        # For Laplace noise, L1 loss is a more natural fit than L2.
        # The base class already supports this, so we can just call it.
        return super().p_losses(denoise_model, x_start, t, noise, loss_type)
