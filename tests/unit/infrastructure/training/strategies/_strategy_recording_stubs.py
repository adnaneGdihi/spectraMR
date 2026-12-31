"""Stand-in generators and batch fields for the strategies the plain stub cannot drive."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, ClassVar

import torch
from torch import nn

from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.generators.cycle_gan import ResNetGenerator
from spectramr.models.generators.stargan_v2 import StarGANv2Generator

from ._diffusion_golden import B, GoldenStub
from ._diffusion_golden import H as SIZE


class _Once(dict):
    """A registry the group modules share: a second entry under one name would replace the first."""

    def __setitem__(self, key: str, value: Any) -> None:
        if key in self:
            raise KeyError(f"{key!r} is already registered")
        super().__setitem__(key, value)

    def update(self, *args: Any, **kwargs: Any) -> None:
        for key, value in dict(*args, **kwargs).items():
            self[key] = value


GENERATORS: dict[str, type[GoldenStub]] = _Once()
FIELDS: dict[str, Callable[[Any], Any]] = _Once()
#: Data loaders by strategy, for the ones whose step reads ``env.data_loaders``.
LOADERS: dict[str, Callable[[], dict[str, Any]]] = _Once()
#: Real discriminators for strategies that grow or read their critic.
CRITICS: dict[str, Callable[[dict[str, Any]], nn.Module]] = _Once()


def _rand(*shape: int, seed: int = 5) -> torch.Tensor:
    return torch.rand(*shape, generator=torch.Generator().manual_seed(seed))


class _FieldStub(GoldenStub):
    """``encode``/``render`` of a field-conditioned content encoder."""

    def encode(self, x: torch.Tensor, b: Any = None) -> torch.Tensor:
        return x * (1 + self.w)

    def render(self, q: torch.Tensor, b: Any = None, contrast: Any = None) -> torch.Tensor:
        return self.forward(q)


class _BottleneckStub(GoldenStub):
    """A variational encoder/decoder pair."""

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x * self.w, x * self.w * 0.5

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * (0.5 * logvar).exp()

    def decode(self, z: torch.Tensor, size: Any = None) -> torch.Tensor:
        return self.forward(z)


class _RelaxometryStub(GoldenStub):
    """Parameter maps, a signal render and a residual branch."""

    def predict_parameters(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        base = x[:, :1].abs() * (1 + self.w)
        return base, base + 0.5, base + 0.2, base * 0.1 + 1.0

    def render(self, params: tuple[torch.Tensor, ...], b: torch.Tensor) -> torch.Tensor:
        return (params[0] * (1 - torch.exp(-1.0 / params[1]))).clamp(0.0, 1.0)

    def opaque_residual(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return 0.1 * self.w * y


class _PairStub(GoldenStub):
    """Translation and identity reconstruction from one call."""

    use_koopman_semigroup = False

    def forward(self, x: torch.Tensor, t: Any = None, *args: Any, **kwargs: Any) -> Any:
        y = super().forward(x)
        return (y, y * 0.9) if "field_strength" in kwargs else y


class _TimedStub(GoldenStub):
    """A denoiser that declares it reads the timestep, and takes nothing else."""

    _denoiser_takes_time = True

    def forward(self, x: torch.Tensor, t: Any = None) -> torch.Tensor:
        return super().forward(x)


class _PromptStub(GoldenStub):
    """A backbone conditioned on an acquisition prompt."""

    def forward(
        self, x: torch.Tensor, t: Any = None, acquisition_prompt: Any = None
    ) -> torch.Tensor:
        return super().forward(x)


class _PolicyStub(GoldenStub):
    """A degradation-policy network: axes, attributes and Bernoulli/Beta/value heads."""

    axes: ClassVar[list[str]] = [
        "complex_gaussian",
        "resolution_snr",
        "t2star_blur",
        "partial_fourier",
    ]
    attributes: ClassVar[list[str]] = ["ecfd", "pegc", "hfrw", "psdc"]
    severity_axes: ClassVar[dict[str, Any]] = {}

    def forward(self, x: torch.Tensor, t: Any = None, *args: Any, **kwargs: Any) -> torch.Tensor:
        return x.float().mean(-1, keepdim=True) * self.w

    def heads(self, features: torch.Tensor) -> SimpleNamespace:
        n = features.repeat(1, len(self.axes))
        return SimpleNamespace(
            on=torch.distributions.Bernoulli(logits=n),
            strength=torch.distributions.Beta(2.0 + n.sigmoid(), 2.0 + self.w.sigmoid()),
            value=features[:, 0],
        )


class _ConvStub(GoldenStub):
    """A generator with a real convolution, for spectral normalisation."""

    def __init__(self, kspace_process: Any = None) -> None:
        super().__init__(kspace_process)
        self.conv = nn.Conv2d(1, 1, 3, padding=1)

    def forward(self, x: torch.Tensor, t: Any = None, *args: Any, **kwargs: Any) -> torch.Tensor:
        y = super().forward(x)
        return y + self.conv(y.reshape(-1, 1, *y.shape[-2:])).reshape(y.shape)


class _AutoencoderStub(GoldenStub):
    """``(reconstruction, latent)`` with per-field T1 maps."""

    fields = torch.tensor([0.05, 0.5, 1.5, 3.0, 7.0])

    def forward(self, x: torch.Tensor, t: Any = None, *args: Any, **kwargs: Any) -> Any:
        y = super().forward(x)
        return y, y

    def relaxation_maps(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return latent.abs() + 0.5, latent.abs() + 0.1


class _ParameterMapStub(GoldenStub):
    """A ``{'t1','t2','pd'}`` parameter-map head."""

    def forward(self, x: torch.Tensor, t: Any = None, *args: Any, **kwargs: Any) -> Any:
        y = super().forward(x)[:, :1].abs()
        return {"t1": y * 1000 + 500, "t2": y * 50 + 40, "pd": y + 0.5}


class _EmbeddingStub(GoldenStub):
    """An embedding of the input's own width: a cosine over one entry has no gradient."""

    def forward(self, x: torch.Tensor, t: Any = None, *args: Any, **kwargs: Any) -> torch.Tensor:
        return x * (1 + self.w) + self.w * x.roll(1, dims=-1)


GENERATORS.update(
    embedding=_EmbeddingStub,
    maps=_ParameterMapStub,
    autoencoder=_AutoencoderStub,
    field=_FieldStub,
    bottleneck=_BottleneckStub,
    relaxometry=_RelaxometryStub,
    pair=_PairStub,
    timed=_TimedStub,
    prompt=_PromptStub,
    policy=_PolicyStub,
    conv=_ConvStub,
)


#: Real networks, where a stand-in would be meaningless, at the arm's ``model_kwargs``
#: (frozen arms declare tiny widths).
REAL: dict[str, Callable[[dict[str, Any]], nn.Module]] = _Once(
    {
        "stargan": lambda m: StarGANv2Generator(m["in_channels"], **m["model_kwargs"]),
        "cyclegan": lambda m: ResNetGenerator(
            m["in_channels"], m["out_channels"], **m["model_kwargs"]
        ),
    }
)


def _time_axis(config: Any) -> torch.Tensor:
    spec, perf = config.data.spectroscopy, config.data.perfusion
    if spec is not None and spec.enabled:
        return torch.arange(spec.num_points) * spec.dwell_time_s
    return torch.arange(perf.num_frames) * perf.temporal_resolution_s


def _channels(config: Any) -> int:
    return config.model.in_channels


FIELDS.update(
    acquisition=lambda c: torch.tensor([[2.0, 0.03, 0.9, 1.0, 1.5]]).repeat(B, 1),
    snr_map=lambda c: _rand(B, 1, SIZE, SIZE) * 20 + 5,
    sources=lambda c: _rand(B, 3, 1, SIZE, SIZE),
    source_field_strengths=lambda c: torch.tensor([[0.1, 1.5, 3.0]]).repeat(B, 1),
    b0_trace=lambda c: _rand(B, 64),
    kspace=lambda c: _rand(B, _channels(c), SIZE, SIZE) - 0.5,
    # A centred DC peak, which the DomainBridge guard requires of measured k-space.
    measured_dc=lambda c: fft2c(_rand(B, 1, SIZE, SIZE) + 0j) * 0.05,
    gradient_waveform=lambda c: _rand(B, 2, 64),
    trajectory=lambda c: _rand(B, 64, 2) - 0.5,
    phase_echoes=lambda c: _rand(B, 3, 8, SIZE, SIZE) - 0.5,
    TE=lambda c: torch.tensor([0.004, 0.008, 0.012]),
    brain_mask=lambda c: torch.ones(B, 1, 8, SIZE, SIZE),
    kspace_reps=lambda c: _rand(B, 3 * _channels(c), SIZE, SIZE) - 0.5,
    observed_contrasts=lambda c: _rand(B, _channels(c), SIZE, SIZE),
    t_s=lambda c: _time_axis(c),
    predicted_params=lambda c: {
        "M0": _rand(B, 1, SIZE, SIZE) + 0.5,
        "T1": _rand(B, 1, SIZE, SIZE) + 0.8,
        "T2": _rand(B, 1, SIZE, SIZE) * 0.1 + 0.05,
    },
    target_contrast=lambda c: _rand(B, 1, SIZE, SIZE),
    target_sequence=lambda c: {"family": "spin_echo", "TR": 2.0, "TE": 0.03},
    contrast_params=lambda c: [
        {"TR_ms": 2000.0, "TE_ms": 30.0 * (i + 1), "FA_deg": 90.0} for i in range(_channels(c))
    ],
    phase_residual=lambda c: _rand(B, 1, SIZE, SIZE) - 0.5,
    coil_maps=lambda c: torch.ones(B, max(_channels(c) // 2, 1), SIZE, SIZE, dtype=torch.complex64),
    acquisition_metadata=lambda c: {
        "TR": [2.0] * B,
        "TE": [0.03] * B,
        "FA": [90.0] * B,
        "B0": [3.0] * B,
    },
    target1=lambda c: _rand(B, 1, SIZE, SIZE),
)
