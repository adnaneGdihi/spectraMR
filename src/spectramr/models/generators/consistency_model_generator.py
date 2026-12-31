"""Consistency Model Generator for MRI Reconstruction.

Implements Consistency Models for fast 1-2 step inference.
The model learns to map any point on the ODE trajectory directly to x_0.

References:
- Song et al., "Consistency Models," ICML 2023
- Application to inverse problems: Chung et al., ICLR 2023
"""

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.blocks.timestep_embedding import private_sinusoid_frequencies
from spectramr.models.diffusion.objective_pair import ObjectivePair, concat_condition
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

logger = logging.getLogger(__name__)


class ConsistencyUNet(nn.Module):
    """U-Net backbone for consistency model."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        features: list[int] | None = None,
        time_dim: int = 256,
    ):
        """
        Args:
            in_channels (int): Input channels.
            out_channels (int): Output channels.
            features (list[int] | None): Channel sizes per U-Net level. Defaults to [64, 128, 256, 512].
            time_dim (int): Time embedding dimension.
        """
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]
        self.time_dim = time_dim

        # Time embedding (sinusoidal + MLP)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

        # Encoder
        self.encoder = nn.ModuleList()
        self.time_projections = nn.ModuleList()
        ch = in_channels
        for feat in features:
            self.encoder.append(
                nn.Sequential(
                    nn.Conv2d(ch, feat, 3, padding=1),
                    nn.GroupNorm(8, feat),
                    nn.SiLU(),
                    nn.Conv2d(feat, feat, 3, padding=1),
                    nn.GroupNorm(8, feat),
                    nn.SiLU(),
                )
            )
            self.time_projections.append(nn.Linear(time_dim, feat))
            ch = feat

        # Decoder
        self.decoder = nn.ModuleList()
        for i in range(len(features) - 1, 0, -1):
            self.decoder.append(
                nn.Sequential(
                    nn.Conv2d(features[i] + features[i - 1], features[i - 1], 3, padding=1),
                    nn.GroupNorm(8, features[i - 1]),
                    nn.SiLU(),
                    nn.Conv2d(features[i - 1], features[i - 1], 3, padding=1),
                    nn.GroupNorm(8, features[i - 1]),
                    nn.SiLU(),
                )
            )

        self.out = nn.Conv2d(features[0], out_channels, 3, padding=1)

    def get_timestep_embedding(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        """Create sinusoidal timestep embeddings."""
        half_dim = dim // 2
        emb = private_sinusoid_frequencies(half_dim, t.device)
        emb = t.unsqueeze(-1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input [B, C, H, W]
            t: Timestep [B]

        Returns:
            Output [B, C, H, W]"""
        # Time embedding
        t_emb = self.get_timestep_embedding(t, self.time_dim)
        t_emb = self.time_mlp(t_emb)

        # Encoder
        skips = []
        h = x
        for i, (block, time_proj) in enumerate(
            zip(self.encoder, self.time_projections, strict=False)
        ):
            h = block(h)
            # Add time conditioning
            h = h + time_proj(t_emb).view(-1, h.shape[1], 1, 1)
            skips.append(h)
            if i < len(self.encoder) - 1:
                h = F.avg_pool2d(h, 2)

        # Decoder
        for i, block in enumerate(self.decoder):
            h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
            skip = skips[-(i + 2)]
            h = torch.cat([h, skip], dim=1)
            h = block(h)

        return self.out(h)


@register_model(
    name="consistency_model",
    training_mode="diffusion",
    spatial_dims=(2,),
    input_domain="image",
    output_domain="image",
    accepts_complex=False,
    requires_paired_data=True,
)
class ConsistencyModelGenerator(nn.Module, IGenerator):
    """Consistency Model for MRI Reconstruction.

    Key idea: Learn a consistency function f_θ(x_t, t) that maps any point
    on the ODE trajectory to x_0, satisfying f(x_t, t) = f(x_t', t') for all
    t, t' on the same trajectory.

    For inference, this allows 1-step generation: x_0 = f_θ(x_T, T)

    ``DiffusionTrainingStrategy`` trains it by Consistency Training (CT). Input channels
    beyond ``out_channels`` carry the measured image.
    """

    #: The diffusion loss pass takes its regression pair from :meth:`objective_pair`.
    owns_training_objective = True

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        features: list[int] | None = None,
        time_embedding_dim: int = 256,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        rho: float = 7.0,
        distillation_steps: int = 2,
        num_timesteps: int | None = None,
        discretization_steps: int = 18,
        **kwargs,
    ):
        """
        Args:
            in_channels (int): Input channels: the noisy image plus the condition, if any.
            out_channels (int): Image channels.
            features (list[int] | None): Channel sizes per U-Net level. Defaults to [64, 128, 256, 512].
            time_embedding_dim (int): Time embedding dimension.
            sigma_min (float): Minimum noise sigma.
            sigma_max (float): Maximum noise sigma.
            rho (float): Schedule exponent (rho=7 matches CM paper).
            distillation_steps (int): Sampling steps of :meth:`generate`.
            num_timesteps (int | None): Horizon an integer timestep is drawn from
                (``training.diffusion.timesteps``, injected by the builder).
            discretization_steps (int): Intervals of the noise grid CT draws adjacent pairs from.
        """
        if in_channels < out_channels or discretization_steps < 1:
            raise ValueError(
                f"consistency_model needs in_channels >= out_channels and discretization_steps "
                f">= 1; got {in_channels}, {out_channels} and {discretization_steps}."
            )
        if features is None:
            features = [64, 128, 256, 512]
        logger.debug(
            f"DEBUG: ConsistencyModelGenerator Init - in_channels={in_channels}, kwargs_keys={list(kwargs.keys())}"
        )
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.rho = rho
        self.distillation_steps = distillation_steps
        self.condition_channels = in_channels - out_channels
        self.discretization_steps = int(discretization_steps)
        self.num_timesteps = None if num_timesteps is None else int(num_timesteps)
        self._train_range_checked = False

        # Main network
        self.net = ConsistencyUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            features=features,
            time_dim=time_embedding_dim,
        )

        # Skip connection scaling (from Consistency Models paper)
        # c_skip(t) and c_out(t) for parameterization
        self.register_buffer("_sigma_data", torch.tensor(0.5))

    def c_skip(self, sigma: torch.Tensor) -> torch.Tensor:
        """Skip connection coefficient; 1 at ``sigma_min``, where f(x, sigma_min) = x."""
        return (self._sigma_data**2) / ((sigma - self.sigma_min) ** 2 + self._sigma_data**2)

    def c_out(self, sigma: torch.Tensor) -> torch.Tensor:
        """Output coefficient; 0 at ``sigma_min``."""
        return (sigma - self.sigma_min) * self._sigma_data / torch.sqrt(sigma**2 + self._sigma_data**2)

    def c_in(self, sigma: torch.Tensor) -> torch.Tensor:
        """Input scaling."""
        return 1.0 / torch.sqrt(sigma**2 + self._sigma_data**2)

    def t_to_sigma(self, t: torch.Tensor) -> torch.Tensor:
        """Karras schedule over unit time: ``t = 0`` is ``sigma_min``, ``t = 1`` is ``sigma_max``."""
        rho_inv = 1.0 / self.rho
        sigma = (
            self.sigma_min**rho_inv + t * (self.sigma_max**rho_inv - self.sigma_min**rho_inv)
        ) ** self.rho
        return sigma

    def _unit_time(self, t: torch.Tensor) -> torch.Tensor:
        """Noise time in ``[0, 1]`` from either convention a caller uses.

        An integer tensor is a diffusion timestep in ``[0, num_timesteps)`` and is
        divided by the horizon; a floating tensor is already unit time. The range is
        checked on every eval call and on the first training call only, so the
        training step carries no per-step host sync.
        """
        if torch.is_floating_point(t):
            low, high, unit = 0.0, 1.0, t
        else:
            if self.num_timesteps is None:
                raise ValueError(
                    "ConsistencyModelGenerator received an integer timestep but no "
                    "num_timesteps: it cannot place the step on the noise schedule."
                )
            low, high = 0, self.num_timesteps - 1
            unit = t.to(torch.get_default_dtype()) / max(self.num_timesteps - 1, 1)
        if not (self.training and self._train_range_checked):
            self._train_range_checked = self._train_range_checked or self.training
            if bool(((t < low) | (t > high)).any()):
                raise ValueError(
                    f"timestep outside [{low}, {high}] (got min {t.min().item()}, max "
                    f"{t.max().item()}); the schedule is undefined there."
                )
        return unit

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor | None = None,
        condition: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Noisy image ``x_0 + sigma(t) * n`` [B, C, H, W]
            t: Timestep [B] (optional, defaults to sigma_max for inference)
            condition: Measured image, the input channels beyond ``out_channels``

        Returns:
            Denoised output [B, C, H, W]"""
        B = x.shape[0]

        if t is None:
            # Default to highest noise level for single-step inference
            t = torch.ones(B, device=x.device)

        t = self._unit_time(t)
        sigma = self.t_to_sigma(t)
        sigma_view = sigma.view(B, 1, 1, 1)

        # Apply consistency model parameterization
        c_skip = self.c_skip(sigma_view)
        c_out = self.c_out(sigma_view)
        c_in = self.c_in(sigma_view)

        # Network prediction
        raw_output = self.net(concat_condition(c_in * x, condition, self.condition_channels), t)

        # Skip connection + output scaling
        return c_skip * x + c_out * raw_output

    def multistep_inference(
        self,
        x: torch.Tensor,
        steps: int = 2,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Multistep consistency sampling (Song et al. 2023, Algorithm 1).

        Args:
            x: Standard normal noise [B, C, H, W]; scaled to ``sigma_max`` here.
            steps: Number of network evaluations (1-2 typical)
            condition: Measured image the network was trained with.

        Returns:
            The clean-image estimate of the last evaluation.
        """
        ts = torch.linspace(1.0, 0.0, steps + 1, device=x.device)[:-1]
        sample = self.forward(self.sigma_max * x, ts[0].expand(x.shape[0]), condition)
        for t in ts[1:]:
            # The estimate already sits at sigma_min, so only the remaining variance is added.
            spread = torch.sqrt(self.t_to_sigma(t) ** 2 - self.sigma_min**2)
            noisy = sample + spread * torch.randn_like(sample)
            sample = self.forward(noisy, t.expand(x.shape[0]), condition)
        return sample

    def objective_pair(
        self, network: nn.Module, x_0: torch.Tensor, condition: torch.Tensor | None = None
    ) -> ObjectivePair:
        """The consistency-training pair: this model at two adjacent levels of one noise draw.

        The lower level is the target and carries no gradient; at ``sigma_min`` it is ``x_0``
        itself, which ties the chain of regressions to the data. ``network`` is this model as
        the trainer wrapped it.
        """
        b = x_0.shape[0]
        level = torch.randint(0, self.discretization_steps, (b,), device=x_0.device)
        noise = torch.randn_like(x_0)

        def at(index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            t = index / self.discretization_steps
            return x_0 + self.t_to_sigma(t).view(b, *([1] * (x_0.dim() - 1))) * noise, t

        x_hi, t_hi = at(level + 1)
        prediction = network(x_hi, t_hi, condition=condition)
        with torch.no_grad():
            target = self.forward(*at(level), condition=condition)
        horizon = (self.num_timesteps or self.discretization_steps + 1) - 1
        return ObjectivePair(prediction, target, x_hi, (t_hi * horizon).long())

    def generate(self, z: torch.Tensor, **kwargs) -> torch.Tensor:
        """Generate output from standard normal noise ``z``."""
        return self.multistep_inference(z, steps=self.distillation_steps, **kwargs)

    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape

    @property
    def name(self) -> str:
        return "consistency_model_generator"
