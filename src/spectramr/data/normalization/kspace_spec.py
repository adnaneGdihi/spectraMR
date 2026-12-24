"""The one resolver for k-space normalization parameters (issue #572)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from spectramr.data.normalization.kspace_knobs import spec_kwargs_from_data_config
from spectramr.data.normalization.kspace_robust import (
    denormalize_kspace_robust,
    normalize_kspace_robust,
)
from spectramr.data.normalization.kspace_scale import (
    _SCALE_DOMAIN_FNS,
    _SOURCE_KSPACE_KEYS,
    _TARGET_FIRST_ORDER,
    KSPACE_SCALE_DOMAINS,
    KSPACE_SCALE_REFERENCES,
    MASK_INVARIANT_SCALE_DOMAINS,
)


@dataclass(frozen=True)
class KSpaceNormalizationSpec:
    """The ONE resolver for k-space normalization parameters (issue #572).

    Training normalizes through ``KSpaceNormalizationTransform``, driven by
    ``data.processing.kspace_percentile`` / ``.enable_log_scaling`` /
    ``.kspace_scale_domain`` (this docstring taught the flat pre-decomposition
    spelling for the whole campaign in which :meth:`from_data_config` was silently
    reading it). The inference strategies used to key off an unrelated block
    (``data.normalization_kwargs`` — which belongs to ``normalization_type``, the
    *image* normalization strategy) and never applied ``log_scaling`` at all, so
    a model trained on percentile-divided, log-compressed k-space was fed raw
    k-space at inference and its output decoded with the wrong inverse.

    One resolver, read by every consumer — the same discipline as
    ``build_loss_weight_table`` for loss weights (pitfall #13b).

    The spatial plane is always the two axes after *channel_dim*, so this works
    for TorchIO ``(C, H, W, D)`` (``channel_dim=0``) and batched inference
    ``(B, C, H, W)`` (``channel_dim=1``) alike.
    """

    enabled: bool = False
    percentile: float = 0.99
    log_scaling: bool = False
    scale_domain: str = "kspace"
    center_fraction: float | None = None
    eps: float = 1e-8
    #: ``data.acquisition.phase_encode_axis``: the plane dimension the ``acs``
    #: band runs along. Read only by ``scale_domain='acs'``, which requires it.
    phase_encode_axis: int | None = None
    #: ``data.processing.kspace_scale_reference``: which subject image the
    #: transform measures the scale on. Batch-level callers pass the tensor
    #: themselves and do not read it.
    scale_reference: str = "target"

    def __post_init__(self) -> None:
        if self.scale_reference not in KSPACE_SCALE_REFERENCES:
            raise ValueError(
                f"[KSpaceNormalizationSpec] Unknown scale_reference="
                f"{self.scale_reference!r}. Valid: {list(KSPACE_SCALE_REFERENCES)}."
            )
        if self.scale_domain not in KSPACE_SCALE_DOMAINS:
            raise ValueError(
                f"[KSpaceNormalizationSpec] Unknown scale_domain="
                f"{self.scale_domain!r}. Valid: {list(KSPACE_SCALE_DOMAINS)}."
            )
        if self.scale_domain in ("acs", "acs_window") and not (
            self.center_fraction is not None and 0.0 < self.center_fraction <= 1.0
        ):
            raise ValueError(
                f"[KSpaceNormalizationSpec] scale_domain={self.scale_domain!r} reads a centred "
                "calibration region of center_fraction and needs a fraction in (0, 1]; got "
                f"{self.center_fraction!r}."
            )
        if self.scale_domain == "acs" and self.phase_encode_axis not in (-1, -2):
            raise ValueError(
                "[KSpaceNormalizationSpec] scale_domain='acs' reads a band of phase-encode "
                "lines and needs data.acquisition.phase_encode_axis (-1 or -2); got "
                f"{self.phase_encode_axis!r}. Measure it with "
                "scripts/physics/measure_phase_encode_axis.py (#2160)."
            )

    @property
    def log_compressed(self) -> bool:
        """Whether k-space leaves the data path ``log1p``-compressed.

        The one answer every reader of that fact consumes (#2353). The
        compression runs inside :meth:`normalize`, which is a no-op when the
        spec is disabled, so ``log_scaling`` alone is a declaration that
        ``enable_kspace_normalization: false`` leaves inert — and a reader that
        trusted it would ``expm1`` k-space that was never compressed.
        """
        return self.enabled and self.log_scaling

    @classmethod
    def from_data_config(cls, data: Any) -> KSpaceNormalizationSpec:
        """Resolve from a ``DataConfigSchema`` or the equivalent plain dict
        (:func:`~spectramr.data.normalization.kspace_knobs.spec_kwargs_from_data_config`)."""
        return cls(**spec_kwargs_from_data_config(data))

    # -- scale ------------------------------------------------------------

    def refuse_undersampled_scale(self, *, network_scale_invariant: bool, where: str) -> None:
        """Raise when a deployed scale would be measured on an undersampled measurement.

        Training measures the scale on the full input before any mask; on an acquired
        (undersampled) file the same measurement comes out smaller (about 0.86x at R2 down
        to 0.55x at R16-32 for ``image``), so a network whose input is in units of the scale
        sees inputs it was never trained on. Nothing to refuse when the spec is off, when the
        domain is mask-invariant, or when the network reads k-space in noise units, where the
        scale cancels.

        Args:
            network_scale_invariant: The model divides the scale back out before its
                backbone (``model_kwargs.network_kspace_units`` other than ``none``).
            where: The route measuring the scale, named in the message.

        Raises:
            ValueError: Otherwise, saying which declaration would make the scale reproducible.
        """
        if (
            not self.enabled
            or network_scale_invariant
            or self.scale_domain in MASK_INVARIANT_SCALE_DOMAINS
        ):
            return
        raise ValueError(
            f"{where}: the k-space scale would be measured on an undersampled measurement "
            f"(kspace_scale_domain={self.scale_domain!r}, reference={self.scale_reference!r}), "
            "which is smaller than the full-input scale training divided by, and this arm's "
            "network reads k-space in units of that scale. Declare a mask-invariant scale "
            "(data.processing.kspace_scale_domain: acs, with log_scaling_center_fraction no "
            "wider than the guaranteed core, then retrain), or a scale-invariant network "
            "(model.model_kwargs.network_kspace_units: noise or noise_log1p), or predict on "
            "fully sampled input (data.modes.infer.input_sampling: retrospective)."
        )

    def select_reference(self, available: Sequence[str], *, deployed: bool = False) -> str:
        """The image the scale is measured on, given the images a caller holds.

        One owner for the choice, read by training (``KSpaceNormalizationTransform``)
        and by every predict path. Training (``deployed=False``) takes the declared
        order: ``input`` when ``scale_reference="input"`` (the acquired measurement
        if the dataset published one), else the first of ``kspace``/``target``/
        ``input`` present.

        Deployment (``deployed=True``) holds only the undersampled input. A declared
        ``input`` is that input. A declared ``target`` is not available there, so
        it is read off the input only for a domain in
        :data:`MASK_INVARIANT_SCALE_DOMAINS`; any other domain raises, because a
        scale measured on the undersampled input differs from the training one.
        A disabled spec applies no scale, so it never raises.

        Args:
            available: Image keys the caller holds, in any order.
            deployed: ``True`` at predict/infer time.

        Returns:
            The key of the image to measure on (for ``deployed=True``, ``"input"``).

        Raises:
            ValueError: ``deployed=True``, the declared reference is ``target``, and the
                scale domain is not mask-invariant.
            KeyError: No image the declared reference can use is in *available*.
        """
        if deployed:
            if "input" not in available:
                raise KeyError(
                    "[KSpaceNormalizationSpec] predict measures the scale on the input, "
                    f"but the caller holds only {list(available)}."
                )
            if not self.enabled or self.scale_reference == "input":
                return "input"
            if self.scale_domain in MASK_INVARIANT_SCALE_DOMAINS:
                return "input"
            raise ValueError(
                f"[KSpaceNormalizationSpec] data.processing.kspace_scale_reference is "
                f"'target' and scale_domain={self.scale_domain!r} is not invariant to the "
                "undersampling mask, so the training scale (measured on the target) cannot "
                "be reproduced from the input at predict time. Declare "
                "kspace_scale_reference: input, or scale_domain: acs."
            )
        if self.scale_reference == "input":
            if "input" in available:
                return "input"
            raise KeyError(
                "[KSpaceNormalizationTransform] data.processing.kspace_scale_reference "
                "is 'input', but the subject carries no 'input' k-space image "
                f"(k-space images: {sorted(available)}). Serve an input or "
                "declare kspace_scale_reference: target."
            )
        for key in _TARGET_FIRST_ORDER:
            if key in available:
                return key
        for key in available:
            if key not in _SOURCE_KSPACE_KEYS:
                return key
        raise KeyError(f"no k-space image to measure the scale on in {list(available)}")

    def compute_scale(
        self, kspace: torch.Tensor, *, channel_dim: int = 0, reference: str
    ) -> torch.Tensor:
        """Robust scale for *kspace*, measured in :pyattr:`scale_domain`.

        ``acs`` is the image-domain scale of the centred ``center_fraction``
        band of phase-encode lines alone, so it is the same at every rung and at
        inference, where only the undersampled measurement exists.

        Args:
            kspace: The tensor the scale is measured on.
            channel_dim: Channel axis of *kspace*.
            reference: The role *kspace* plays, ``"target"`` (fully sampled) or
                ``"input"`` (as acquired). Required so that no caller measures a
                scale without saying on what; the predict-time guard is
                :meth:`select_reference`.
        """
        if reference not in KSPACE_SCALE_REFERENCES:
            raise ValueError(
                f"[KSpaceNormalizationSpec] Unknown reference={reference!r}. "
                f"Valid: {list(KSPACE_SCALE_REFERENCES)}."
            )
        return _SCALE_DOMAIN_FNS[self.scale_domain](self, kspace, channel_dim % kspace.ndim)

    # -- apply ------------------------------------------------------------

    def normalize(
        self,
        kspace: torch.Tensor,
        *,
        scale: torch.Tensor | float | None = None,
        channel_dim: int = 0,
        reference: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Percentile divide + optional log1p, exactly as training applied it.

        Returns ``(normalized, scale)``. A disabled spec is a no-op returning a
        unit scale, so callers never branch on ``enabled`` themselves. *reference*
        is the role of *kspace* (see :meth:`compute_scale`), used when *scale* is
        not given.
        """
        if not self.enabled:
            return kspace, torch.ones((), device=kspace.device)
        if scale is None:
            scale = self.compute_scale(kspace, channel_dim=channel_dim, reference=reference)
        return normalize_kspace_robust(
            kspace,
            scale=scale,
            log_scaling=self.log_scaling,
            channel_dim=channel_dim,
            eps=self.eps,
        )

    def denormalize(
        self,
        kspace: torch.Tensor,
        scale: torch.Tensor | float,
        *,
        channel_dim: int = 0,
    ) -> torch.Tensor:
        """Exact inverse of :meth:`normalize` (expm1 then rescale)."""
        if not self.enabled:
            return kspace
        return denormalize_kspace_robust(
            kspace,
            scale,
            log_scaling=self.log_scaling,
            channel_dim=channel_dim,
            eps=self.eps,
        )


def enabled_kspace_spec(**options: Any) -> KSpaceNormalizationSpec:
    """An enabled k-space spec from explicit options, for a stage built outside the arm's chain."""
    return KSpaceNormalizationSpec(enabled=True, **options)
