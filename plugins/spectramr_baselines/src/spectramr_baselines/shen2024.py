"""Shen et al. -- k-space cold diffusion without noise.

Shen G, Li M, Farris CW, Anderson S, Zhang X. "Learning to Reconstruct Accelerated MRI
Through K-space Cold Diffusion without Noise." arXiv:2311.10162, 2023.
Upstream: https://github.com/GuoyaoShen/K-SapceColdDIffusion

The forward process hides the cells of a folded acquisition mask in a random order, so
t=0 is fully sampled and t=T is exactly the accelerated measurement. Training and
validation both run the authors' ``KspaceDiffusion`` (``diffusion/kspace_diffusion.py``)
around their own ``Unet``, through
:class:`~spectramr_baselines.strategy.UpstreamProcessStrategy`.

Masks are the k-space cohort's phase-encode line masks (``VALIDATION_MASK_SOURCE =
cohort_ladder``), handed in by the strategy for training and validation; the folded mask
is one row of the line mask, so each hidden cell is one line. Training draws the level
per sample from ``train_accelerations``, an extension: the authors train one model per
fixed rate.

The network sees the complex image, as the paper describes. The authors' data transform
(``utils/data_transform.py:51-65``) instead folds the real and imaginary parts to their
absolute values; that fold needs the fully sampled image before masking, so it cannot be
formed from a masked measurement and is not reproduced. Intensities are scaled by
``1 / max|zero-filled image|`` as the transform does, and the scale is undone on the way
out.

The upstream ships no licence file, and ``external/baselines/shen2024`` is pinned as a
submodule; redistributing its code is a decision for the project owner (#2095).
"""

from __future__ import annotations

import functools
import importlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.models.baselines._base import (
    BaselineAdapter,
    CoilHandling,
    FFTNorm,
    UpstreamLossFamily,
    ValidationMaskSource,
)
from spectramr.models.registry import register_model
from spectramr_baselines._batch_rows import require_slice_keys, slice_seed
from spectramr_baselines._normalization import (
    peak_magnitude,
    require_image_size,
    to_complex,
    to_real_stack,
)
from spectramr_baselines._upstream_import import upstream_root, vendored_dir

_SHEN_DIR = vendored_dir("shen2024")
_IMAGE_SIZE_KEY = "model.model_kwargs.image_size"


@functools.cache
def _load_upstream(module_name: str, attribute: str) -> Any:
    """Import one name from the vendored Shen repository.

    The repository is written to run from its own root -- ``kspace_diffusion.py`` does
    ``from help_func import print_var_detail`` -- so the root goes on ``sys.path`` for
    the duration of the import. It also ships a ``utils`` package, which is why this
    goes through :func:`upstream_root` rather than a bare insert: CDiffMR and FDB ship
    one too, and whichever is imported first would answer for all three.
    """
    if not _SHEN_DIR.exists():
        raise FileNotFoundError(
            f"Shen 2024 upstream not found at {_SHEN_DIR}. Clone "
            "https://github.com/GuoyaoShen/K-SapceColdDIffusion there (note the "
            "misspelling in the upstream repository name)."
        )
    with upstream_root(_SHEN_DIR):
        module = importlib.import_module(module_name)
        return getattr(module, attribute)


def _device_of(module: torch.nn.Module) -> torch.device:
    """The device a module's parameters are on, defaulting to CPU when it has none."""
    return next(module.parameters(), torch.empty(0)).device


class _InertStepSkip(torch.nn.Module):
    """The authors' network, not called on a reverse step whose output is discarded.

    At step ``t`` of ``x0_step_down`` the sampler returns ``img - D(x0, t) + D(x0, t-1)``,
    and the two degradations differ only if ``int(t * step) != int((t - 1) * step)``,
    the authors' own expression in ``q_sample``. When they agree the network output
    cancels, so the input is returned in its place. Inactive unless ``reveal_step`` is set;
    while active it reads one timestep and one reveal step, so it refuses a batch above one.
    """

    def __init__(self, network: torch.nn.Module) -> None:
        super().__init__()
        self.network = network
        self.reveal_step: float | None = None
        self.calls = 0

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        step = self.reveal_step
        if step is not None and x.shape[0] != 1:
            raise ValueError(
                f"The inert-step skip decides for one slice per call; got a batch of {x.shape[0]}."
            )
        if step is not None and int(t[0] * step) == int((t - 1)[0] * step):
            return x
        self.calls += 1
        return self.network(x, t)


def _line_mask(mask: torch.Tensor, batch: int) -> torch.Tensor:
    """``mask`` as ``[B, 1, H, W]`` float, refused unless binary and constant along dim -2."""
    m = mask.expand(batch, 1, *mask.shape[-2:]).float()
    if not bool(((m == 0) | (m == 1)).all()) or not bool((m == m[..., :1, :]).all()):
        raise ValueError(
            "Shen 2024 takes phase-encode line masks: binary and constant along dim -2, so "
            "that one row is the folded mask whose cells the forward process hides."
        )
    return m


@register_model(name="shen2024_baseline", training_mode="cold_diffusion", output_domain="image")
class Shen2024Baseline(BaselineAdapter):
    """Shen et al. -- k-space cold diffusion that hides acquisition-mask lines, no noise.

    Class attributes:
        PAPER_REF: ``Shen2023:KSpaceColdDiffusion``, arXiv:2311.10162.
        PREFERRED_MASK_TYPE: ``density_nested``, the cohort ladder the arm trains and is
            scored on; the authors' own Gaussian mask draw is not used.
    """

    REPO_NAME = "shen2024"
    PAPER_REF = "Shen2023:KSpaceColdDiffusion"
    PREFERRED_MASK_TYPE = "density_nested"
    PREFERRED_FFT_NORM = FFTNorm.ORTHO
    COIL_HANDLING = CoilHandling.RSS
    # `KspaceDiffusion(..., loss_type='l1')` in the notebook; `p_losses` reduces to
    # `(x_start - x_recon).abs().mean()` (`kspace_diffusion.py:218`).
    UPSTREAM_LOSS_FAMILY = UpstreamLossFamily.L1
    VALIDATION_MASK_SOURCE = ValidationMaskSource.COHORT_LADDER

    def __init__(
        self,
        *,
        in_channels: int = 2,
        out_channels: int = 2,
        base_channels: int = 64,
        dim_mults: tuple[int, ...] = (1, 2, 4, 8),
        image_size: int = 320,
        timesteps: int = 1000,
        train_accelerations: Sequence[float] = (2, 8, 32),
        validation_seed: int = 0,
        **kwargs: object,
    ) -> None:
        """Build the authors' own ``Unet``.

        Defaults are the notebook's: ``Unet(dim=64, dim_mults=(1,2,4,8), channels=2)``
        at ``img_size = 320`` and ``time_steps = 1000``; T is a training constant, since
        the network sees the raw integer t.

        Args:
            train_accelerations: Cohort levels a training sample's mask is drawn from,
                uniformly per sample.
            validation_seed: Seeds the reverse process's cell order, per level and slice.
        """
        super().__init__()
        if in_channels != 2 or out_channels != 2:
            raise ValueError(
                f"Shen 2024 builds `Unet(channels=2)` on single-coil complex data; "
                f"got in_channels={in_channels}, out_channels={out_channels}. The "
                "method handles multiple coils by looping this 2-channel network over "
                "them (kspace_diffusion.py:215), not by widening it."
            )
        levels = tuple(train_accelerations)
        if not levels or any(
            isinstance(r, bool) or not isinstance(r, (int, float)) or r <= 1 for r in levels
        ):
            raise ValueError(
                "train_accelerations must be a non-empty list of accelerations above 1, "
                f"got {levels!r}."
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.image_size = image_size
        self.timesteps = timesteps
        self.train_accelerations = levels
        self.validation_seed = validation_seed
        self._record_unconsumed(kwargs)

        unet_cls = _load_upstream("net.u_net_diffusion", "Unet")
        self.upstream = unet_cls(dim=base_channels, dim_mults=tuple(dim_mults), channels=2)
        # Off the module graph like `_diffusion`: it holds `self.upstream` a second time.
        object.__setattr__(self, "_denoiser", _InertStepSkip(self.upstream))
        self._diffusion: object | None = None

    def training_accelerations(self) -> tuple[float, ...]:
        """The cohort levels training masks are drawn from (see the module docstring)."""
        return self.train_accelerations

    def _process(self) -> object:
        """Upstream's ``KspaceDiffusion``, built once around the authors' ``Unet``."""
        if self._diffusion is None:
            diffusion_cls = _load_upstream("diffusion.kspace_diffusion", "KspaceDiffusion")
            diffusion = diffusion_cls(
                self._denoiser,
                image_size=self.image_size,
                device_of_kernel=str(_device_of(self.upstream)),
                channels=2,
                timesteps=self.timesteps,
                loss_type="l1",
                blur_routine="Constant",
                train_routine="Final",
                sampling_routine="x0_step_down",
                discrete=False,
            )
            # `diffusion` wraps `self.upstream` as `denoise_fn`, so a plain
            # attribute assignment would register it as an `nn.Module` child and
            # duplicate every parameter into `state_dict()`, which the strict
            # reload in `checkpoint_service`/`checkpoint_director` then refuses.
            # `object.__setattr__` keeps it off the module graph.
            object.__setattr__(self, "_diffusion", diffusion)
        return self._diffusion

    def _measurement(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(scaled masked k-space [B, 1, H, W, 2], folded mask [B, 1, 1, W], scale)``.

        The scale is ``1 / max|zero-filled image|`` under the same mask, the authors'.
        """
        require_image_size(x, self.image_size, type(self).__name__, _IMAGE_SIZE_KEY)
        kspace = fft2c(to_complex(x)) * mask
        scale = 1.0 / peak_magnitude(to_real_stack(ifft2c(kspace)))
        return torch.view_as_real(kspace * scale).contiguous(), mask[:, :, :1, :], scale

    def training_loss(
        self,
        x_0: torch.Tensor,
        batch: dict[str, torch.Tensor] | None = None,
        *,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``KspaceDiffusion.forward`` -- the authors' cell order, timestep and L1.

        Their ``forward`` takes FULLY SAMPLED k-space and hides the folded mask's cells
        itself, so the clean image goes in unmasked; ``mask`` only defines the cells.

        Args:
            x_0: Clean complex image, ``[B, 2, H, W]`` real / imaginary.
            batch: Unused.
            mask: ``[B, 1, H, W]`` line masks, the cohort's fresh per-sample training draws
                at a level drawn per sample, from
                :class:`~spectramr_baselines.strategy.UpstreamProcessStrategy`.

        Returns:
            Upstream's scalar L1.
        """
        del batch
        if mask is None:
            raise ValueError(
                "Shen 2024 trains on the cohort's rung masks, which the strategy passes as "
                "`mask`; there is no private mask to fall back to."
            )
        require_image_size(x_0, self.image_size, type(self).__name__, _IMAGE_SIZE_KEY)
        full = fft2c(to_complex(x_0))
        scale = 1.0 / peak_magnitude(to_real_stack(ifft2c(full * mask)))
        kspace = torch.view_as_real(full * scale).contiguous()
        return self._process()(kspace, mask, mask[:, :, :1, :])

    def forward(self, x: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        """One denoiser pass -- the authors' ``Unet(x, time)``.

        Args:
            x: ``[B, 2, H, W]`` real / imaginary.
            *args: An optional positional timestep.
            **kwargs: ``timesteps=`` or ``t=``.

        Returns:
            ``[B, 2, H, W]``.
        """
        t = kwargs.get("timesteps", kwargs.get("t"))
        if t is None and args:
            t = args[0]
        if t is None:
            t = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        return self.upstream(x, t)

    def sample(
        self, kspace: torch.Tensor, mask: torch.Tensor, mask_fold: torch.Tensor
    ) -> torch.Tensor:
        """``KspaceDiffusion.sample`` from step T, the only start that leaks no ground truth.

        Raises:
            RuntimeError: upstream hard-codes ``.cuda()`` on its per-step timestep
                tensor (``kspace_diffusion.py``), so the loop cannot run off an
                accelerator.
        """
        if kspace.device.type != "cuda":
            raise RuntimeError(
                f"{type(self).__name__}.sample calls upstream KspaceDiffusion.sample, "
                "which hard-codes `.cuda()` on its per-step timestep tensor "
                f"(kspace_diffusion.py), so it cannot run on {kspace.device}. Run this arm "
                "on an accelerator (non-negotiable 9b)."
            )
        return self._reverse(kspace, mask, mask_fold)

    def _reverse(
        self, kspace: torch.Tensor, mask: torch.Tensor, mask_fold: torch.Tensor
    ) -> torch.Tensor:
        """The authors' sampler with inert steps skipped; one slice, ``[1, 1, H, W, 2]`` image."""
        hidden = int((mask_fold == 0).sum())
        with self._revealing(hidden / self.timesteps):
            _xt, _direct, img = self._process().sample(kspace, mask, mask_fold, self.timesteps)
        return img

    @contextmanager
    def _revealing(self, step: float) -> Iterator[None]:
        self._denoiser.reveal_step = step
        try:
            yield
        finally:
            self._denoiser.reveal_step = None

    def validation_sample(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch: dict[str, torch.Tensor] | None = None,
        *,
        mask: torch.Tensor,
        acceleration: float,
        slice_keys: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Reconstruct ``fft2c(input) * mask`` from step T, in the input's units.

        The adapter masks before the sampler sees anything, so no unmeasured sample can
        leak in. The cell order is drawn from the global CPU generator by
        ``torch.randperm``; it is seeded per level and slice identity (``slice_keys``) inside
        ``fork_rng`` so a pass is repeatable, independent of the batch size, and training's
        stream is untouched.
        """
        del target_batch, batch
        x = to_real_stack(input_batch) if torch.is_complex(input_batch) else input_batch
        keys = require_slice_keys(slice_keys, x.shape[0], type(self).__name__)
        m = _line_mask(mask.to(x.device), x.shape[0])
        kspace, fold, scale = self._measurement(x, m)
        slices = []
        for i in range(x.shape[0]):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(
                    slice_seed(self.validation_seed, acceleration, keys[i])
                )
                slices.append(self.sample(kspace[i : i + 1], m[i : i + 1], fold[i : i + 1]))
        image = torch.cat(slices, dim=0)
        recon = torch.cat([image[..., 0], image[..., 1]], dim=1) / scale
        return to_complex(recon) if torch.is_complex(input_batch) else recon

    def provenance(self) -> dict[str, str]:
        """The base record plus the knobs this adapter reads."""
        record = super().provenance()
        record["train_accelerations"] = str(list(self.train_accelerations))
        record["validation_seed"] = str(self.validation_seed)
        record["sampler"] = f"x0_step_down from t={self.timesteps}, inert steps skipped"
        return record


__all__ = ["Shen2024Baseline"]
