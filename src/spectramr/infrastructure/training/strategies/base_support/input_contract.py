"""The image-domain target, input-width contract and model-input declaration; bound into ``BaseTrainingStrategy``."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch

from spectramr.core import snapshot_trace

if TYPE_CHECKING:
    from spectramr.core.snapshot_trace import ChannelSegment

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Domain seam (SSOT): bring a k-space dataloader target into image domain
# ------------------------------------------------------------------ #
def _ensure_image_domain_target(self, target: torch.Tensor) -> torch.Tensor:
    """IFFT a k-space dataloader target to image domain — once, idempotently.

    An image-domain strategy — one whose reconstruction loss, ``val_psnr``
    and cached ``_last_visual_*`` are defined on *images* — must convert a
    k-space target to image domain before using it, or:

      * ``_last_visual_target`` becomes ``|k-space|`` → the saved REAL
        reference renders as a centre-bright k-space blob instead of the
        brain ("k-space-as-the-real-image"), and
      * the motion / marker corruption (which assumes an image input) is
        applied to k-space → garbage, so the FAKE collapses to black and
        ``val_psnr`` goes NaN.

    This is the "k-space-real + black-fake" failure on the svd-coil image-
    output arms exp_p3 / hyper_mamba_meta / method_c (smoke audit
    2026-06-13). ``ConcreteVirtualFiducialStrategy`` / ``IBVFStrategy`` carry
    an equivalent inline guard; this is the shared SSOT seam every other
    image-domain strategy routes through.

    **Domain decision is delegated to the SSOT**
    :func:`~spectramr.infrastructure.training.utils.domain_inference.needs_ifft_for_visualization`,
    NOT to a raw ``dataset_type`` check: ``coil_processing_mode: rss_image`` /
    ``magnitude`` already IFFT inside the dataset's TorchIO pipeline, so those
    arms read ``dataset_type: kspace`` yet deliver an *image*. A naive
    ``dataset_type == "kspace"`` guard would re-FFT that image into k-space —
    the mirror-image regression. The result is cached (config is frozen).

    Only ``ifft2c`` from :mod:`spectramr.infrastructure.physics.fft_ops` is used
    (centred, ``norm="ortho"`` — CLAUDE.md #2; raw ``torch.fft`` calls would
    de-centre the image). The representation is preserved: complex in →
    complex out; ``[B, 2C, H, W]`` real-interleaved in → real-interleaved out.
    A real tensor whose channel count is odd (e.g. a ``target_channels: 1``
    config that stripped the imaginary half) has no complex pair to invert and
    is returned unchanged — such an arm must set ``data.target_channels: 2``
    so the pair survives the collate.

    Idempotent for image-domain data: returns ``target`` untouched whenever
    the SSOT says the targets are not k-space.
    """
    cached = getattr(self, "_target_needs_image_ifft", None)
    if cached is None:
        from spectramr.infrastructure.training.utils.domain_inference import (
            needs_ifft_for_visualization,
        )

        # needs_ifft_for_visualization returns (preds, targets); the target
        # bool already folds in the coil_processing_mode override.
        cached = bool(needs_ifft_for_visualization(self.config)[1])
        self._target_needs_image_ifft = cached
    if not cached:
        return target

    from spectramr.infrastructure.physics.fft_ops import ifft2c

    if torch.is_complex(target):
        return ifft2c(target)

    channels = target.shape[1]
    if channels >= 2 and channels % 2 == 0:
        complex_ksp = torch.complex(target[:, 0::2], target[:, 1::2])
        image = ifft2c(complex_ksp)
        out = torch.empty_like(target)
        out[:, 0::2] = image.real
        out[:, 1::2] = image.imag
        return out

    # Odd / single-channel real target: no imaginary half to invert. The
    # config must keep the complex pair (data.target_channels: 2); we refuse
    # to fabricate phase, so the tensor passes through unchanged.
    return target


def _ensure_input_contract_guard(self) -> None:
    """Install a forward PRE-hook enforcing the model's declared dimension
    contract (Layer 2 of the dimension-contract plan).

    Twin of :meth:`_ensure_generator_output_capture`: one
    ``register_forward_pre_hook`` fires for every paradigm regardless of how
    the strategy invokes the generator, so it never needs per-strategy wiring.

    No-op when the model leaves ``ModelCapabilities`` unannotated (zero risk
    to legacy models) or the guard mode is ``off``. The mode is the validated
    ``SPECTRAMR_DIMENSION_CONTRACT`` knob (``observe`` default → log-only;
    ``enforce`` → raise at iteration 1). The guard asserts only declared,
    universally-safe invariants — see ``dimension_contract.assert_input_contract``.
    """
    if getattr(self, "_input_contract_hook_handle", None) is not None:
        return
    from spectramr.infrastructure.validation.dimension_contract import (
        DimensionContractError,
        assert_input_contract,
        first_tensor,
        resolve_contract_mode,
    )

    mode = resolve_contract_mode()
    if mode == "off":
        return
    gen = getattr(self.env, "generator", None)
    if gen is None or not hasattr(gen, "register_forward_pre_hook"):
        return
    model_type = self.config.model.model_type
    if not model_type:
        return
    try:
        from spectramr.models.registry import get_model_capabilities

        caps = get_model_capabilities(str(model_type))
    except Exception:  # pragma: no cover - defensive
        caps = None
    if caps is None:
        return  # unannotated → no guard installed (zero legacy risk)
    enforce = mode == "enforce"

    def _pre(_module: Any, inputs: Any) -> None:
        if not _module.training:
            return  # the contract covers the training forward, not validation or inference
        x = first_tensor(inputs)
        if x is None:
            return
        try:
            assert_input_contract(x, caps, where=str(model_type))
        except DimensionContractError as exc:
            if enforce:
                raise
            logger.warning("dimension-contract (observe): %s", exc)

    try:
        self._input_contract_hook_handle = gen.register_forward_pre_hook(_pre)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("input-contract guard registration skipped: %s", exc)


def _declare_model_input(
    self,
    tensors: dict[str, Any],
    *,
    extra: dict[str, Any] | None = None,
    in_kspace_keys: set[str] | None = None,
    channel_segments: Mapping[str, Sequence[ChannelSegment]] | None = None,
    log_scaled_keys: set[str] | None = None,
    domain_exact: bool = False,
) -> None:
    """Record the strategy's own names for the input it built, with how they render.

    The forward hooks already record what the model received. This adds the
    strategy's view of it -- for a channel-superposed ``model_input`` (cold
    diffusion's ``cat([x_t, smaps_k])``) the split that renders each half in its
    own domain -- and hands that view to the hooks for the same tensor.
    """
    trace = snapshot_trace.current()
    if trace is None:
        return
    views = self._snapshot_views(
        tensors,
        in_kspace_keys=in_kspace_keys,
        log_scaled_keys=log_scaled_keys,
        segments=channel_segments,
        domain_exact=domain_exact,
    )
    if "model_input" in views:
        trace.model_views["input"] = views["model_input"]
    snapshot_trace.record(
        "strategy",
        "model_input",
        tensors,
        views=views,
        params={"in_kspace_keys": None if in_kspace_keys is None else sorted(in_kspace_keys)},
        extra=extra,
    )
