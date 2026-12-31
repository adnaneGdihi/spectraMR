"""A 3 T volume as the low-field scanner of a known protocol would show it. SIMULATED."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any, Protocol, cast

import torch

from spectramr.infrastructure.physics.kspace_resample import resample_inplane_kspace
from spectramr.infrastructure.physics.low_field.displacement import (
    displacement_rms,
    random_cubic,
)
from spectramr.infrastructure.physics.low_field.inplane import blur_and_noise
from spectramr.infrastructure.physics.low_field.noise import white_noise
from spectramr.infrastructure.physics.low_field.protocols import (
    FEATURES,
    TISSUES,
    LowFieldContrast,
    LowFieldProtocol,
)
from spectramr.infrastructure.physics.low_field.sampling import half_fov_mm, sample_on_grid
from spectramr.infrastructure.physics.mixed_chain import Step

__all__ = [
    "DISPLACEMENTS", "SAMPLINGS", "TARGET_GRIDS", "HighFieldInputs", "LowFieldOptions",
    "convert_to_low_field", "low_field_features",
]  # fmt: skip

SAMPLINGS = ("area", "kspace")
DISPLACEMENTS = ("none", "random", "fitted")
#: ``scanner``: the target carries the same distortion, voxel by voxel with the input.
#: ``anatomy``: the target is undistorted, so a pixelwise loss also sees the shift.
TARGET_GRIDS = ("scanner", "anatomy")
_SUBSAMPLE_MM = 0.8
#: Share of the labelled white matter below which the grid is taken to miss the head.
_MIN_COVERAGE = 0.5


@dataclass(frozen=True)
class LowFieldOptions:
    """Every choice of a conversion; unknown or unread values raise."""

    sampling: str = "area"
    #: Hamming window strength of ``sampling: kspace`` (None: 0.6).
    apodization: float | None = None
    #: Multiple of the measured noise SD; 0 draws none.
    noise_scale: float = 1.0
    displacement: str = "random"
    #: Size of a random distortion (None: 2 mm).
    displacement_rms_mm: float | None = None
    #: The protocol whose fitted map ``displacement: fitted`` applies; it must be the converted one.
    displacement_protocol: str | None = None
    target_grid: str = "scanner"

    def __post_init__(self) -> None:
        for name, known in (
            ("sampling", SAMPLINGS), ("displacement", DISPLACEMENTS), ("target_grid", TARGET_GRIDS),
        ):  # fmt: skip
            if getattr(self, name) not in known:
                raise ValueError(f"{name} must be one of {known}; got {getattr(self, name)!r}")
        if self.apodization is not None and self.sampling != "kspace":
            raise ValueError("apodization is read by sampling: kspace only")
        if self.apodization is not None and not 0.0 <= self.apodization <= 1.0:
            raise ValueError(f"apodization must be in [0, 1]; got {self.apodization}")
        if not 0.0 <= self.noise_scale < float("inf"):
            raise ValueError(f"noise_scale must be finite and >= 0; got {self.noise_scale}")
        if self.displacement_rms_mm is not None:
            if self.displacement != "random":
                raise ValueError("displacement_rms_mm is read by displacement: random only")
            if not 0.0 < self.displacement_rms_mm <= 10.0:
                raise ValueError(
                    f"displacement_rms_mm must be in (0, 10]; got {self.displacement_rms_mm}"
                )
        if (self.displacement == "fitted") != (self.displacement_protocol is not None):
            raise ValueError(
                "displacement: fitted needs displacement_protocol, the protocol it was fitted on, "
                "and nothing else reads that name"
            )


@dataclass(frozen=True)
class HighFieldInputs:
    """One person at 3 T: bias-corrected T1w and T2w on one grid, and a SynthSeg label map.

    Volumes are ``[I, J, K]`` with affines from voxel index to RAS mm.
    """

    t1w: torch.Tensor
    t2w: torch.Tensor
    affine: torch.Tensor
    labels: torch.Tensor
    labels_affine: torch.Tensor

    def __post_init__(self) -> None:
        if self.t1w.shape != self.t2w.shape:
            raise ValueError(f"t1w {tuple(self.t1w.shape)} and t2w {tuple(self.t2w.shape)} differ")

    def sources(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """The tissue indicators and the two images, in the order of ``FEATURES``."""
        labels = self.labels.round().long()
        shares = [
            torch.isin(labels, torch.tensor(v, device=labels.device)) for v in TISSUES.values()
        ]
        if not bool(shares[0].any()):
            raise ValueError(f"no white matter {TISSUES['white_matter']} in the label map")
        images = torch.stack([self.t1w, self.t2w]).float()
        return [(torch.stack(shares).float(), self.labels_affine), (images, self.affine)]


def low_field_features(
    inputs: HighFieldInputs,
    affine: torch.Tensor,
    shape: tuple[int, int, int],
    *,
    displacement: torch.Tensor | None = None,
    pose: torch.Tensor | None = None,
    sampling: str = "area",
    apodization: float | None = None,
) -> torch.Tensor:
    """``[12, S, H, W]`` in the order of ``FEATURES``, the images over their white matter median."""
    steps = affine[:3, :3].norm(dim=0).tolist()
    s, r, c = (max(1, round(v / _SUBSAMPLE_MM)) for v in steps)
    white_labels = torch.tensor(TISSUES["white_matter"], device=inputs.labels.device)
    x = sample_on_grid(
        inputs.sources(), affine, shape, subsamples=(s, r, c), pose=pose,
        displacement=displacement, average_inplane=sampling == "area",
    )  # fmt: skip
    if sampling == "kspace":
        window = 0.6 if apodization is None else apodization
        x = torch.stack([
            resample_inplane_kspace(v, shape[1:], apodization=window, return_to_source_grid=False)
            for v in x
        ])  # fmt: skip
    voxel, source = (m[:3, :3].double().det().abs() for m in (affine, inputs.labels_affine))
    seen = x[0].sum() * voxel / (torch.isin(inputs.labels, white_labels).sum() * source)
    white = x[0] > 0.95
    if float(seen) < _MIN_COVERAGE or not bool(white.any()):
        raise ValueError(f"the grid sees {float(seen):.0%} of the white matter: check the affines")
    shares, images = x[: len(TISSUES)], x[len(TISSUES) :]
    images = images / images[:, white].median(1).values[:, None, None, None]
    return torch.cat([shares, images, images * (1.0 - shares.sum(0)).clamp_min(0.0)])


class ProvidingStep(Step, Protocol):
    """A converter's step standing in for some of the fitted ones (a network, a histogram)."""

    @property
    def provides(self) -> tuple[str, ...]: ...

    def refuse_use(self, *, contrast: str, protocol: str) -> None: ...

    def refuse_people(self, people: Iterable[str], *, use: str) -> None: ...


def _refuse_twice(learned: ProvidingStep, options: LowFieldOptions) -> None:
    for quality, asked in (
        ("noise", options.noise_scale > 0.0), ("geometry", options.displacement != "none"),
    ):  # fmt: skip
        if quality in learned.provides and asked:
            raise ValueError(f"the learned step already provides {quality}: turn the option off")


def _distortion(
    fit: LowFieldContrast, protocol: LowFieldProtocol, options: LowFieldOptions,
    half: tuple[float, float, float], seed: int,
) -> torch.Tensor | None:  # fmt: skip
    if options.displacement == "none":
        return None
    if options.displacement == "random":
        if options.displacement_rms_mm is None:
            fit.measured_displacement()  # the default size is the one measured on such maps
        return random_cubic(options.displacement_rms_mm or 2.0, half, seed)
    if options.displacement_protocol != protocol.name:
        raise ValueError(
            f"the displacement of {options.displacement_protocol!r} does not transfer to {protocol.name!r}"
        )
    return torch.tensor(fit.measured_displacement(), dtype=torch.float64)


def convert_to_low_field(
    inputs: HighFieldInputs,
    protocol: LowFieldProtocol,
    contrast: str,
    affine: torch.Tensor,
    *,
    options: LowFieldOptions,
    seed: int,
    pose: torch.Tensor | None = None,
    learned: ProvidingStep | None = None,
) -> dict[str, Any]:
    """``low_field`` and its 3 T ``target`` (``[S, H, W]``, brain mean about 1) and ``provenance``.

    ``affine`` maps ``(slice, row, column)`` of the protocol's shape to RAS mm. The noise and the
    distortion come from ``seed`` and ``seed + 1``. ``learned`` replaces the fitted contrast, blur
    and noise that it provides (seed ``seed + 2``); asking for a noise or a distortion on top of one
    it provides raises.
    """
    if learned is not None:
        learned.refuse_use(contrast=contrast, protocol=protocol.name)
        _refuse_twice(learned, options)
    provided = frozenset() if learned is None else frozenset(learned.provides)
    fit = protocol.contrast(contrast)
    half = tuple(half_fov_mm(affine, protocol.shape).tolist())
    d = _distortion(fit, protocol, options, half, seed + 1)
    kinds = {"sampling": options.sampling, "apodization": options.apodization}
    x = low_field_features(inputs, affine, protocol.shape, displacement=d, pose=pose, **kinds)
    own = FEATURES.index(contrast.lower())
    moved = d if options.target_grid == "scanner" else None
    if moved is d and options.sampling == "area":
        target = x[own]
    else:
        target = low_field_features(inputs, affine, protocol.shape, displacement=moved, pose=pose)[
            own
        ]
    brain = x[: len(TISSUES)].sum(0) > 0.5
    if "contrast" in provided:
        image = x[own]
    else:
        weights = torch.tensor(fit.coefficients, device=x.device, dtype=x.dtype)
        image = torch.einsum("c,cshw->shw", weights, x)
    if learned is not None:
        image = cast(Any, learned)(image.abs(), seed=seed + 2, brain=brain)
    noise = fit.noise
    out = blur_and_noise(
        image, noise, noise_scale=options.noise_scale,
        blur_px=0.0 if "resolution" in provided else fit.blur_mm / float(affine[:3, 1].norm()),
        level=lambda clean: clean[brain].mean(),
        white=lambda: white_noise(protocol.shape, seed, image.device),
    )  # fmt: skip
    provenance = {
        "status": "SIMULATED",
        "protocol": protocol.name,
        "contrast": contrast,
        "field_t": protocol.field_t,
        "options": asdict(options),
        "seed": seed,
        "blur_mm": fit.blur_mm,
        "contrast_fit": {"kind": fit.basis, "people": protocol.people},
        "not_measured": list(fit.not_measured),
        "noise_fit": {"variance": noise.variance, "law": noise.law, "people": noise.people},
        "displacement_rms_mm": 0.0 if d is None else round(displacement_rms(d), 3),
        "displacement_people": protocol.people if options.displacement == "fitted" else 0,
        "target_grid": options.target_grid,
    }
    if learned is not None:
        provenance["converter"] = learned.stamp()
        provenance["not_measured"] = None  # it describes the physics chain alone
        for quality, key in (("contrast", "contrast_fit"), ("resolution", "blur_mm")):
            if quality in provided:
                provenance[key] = None
    return {"low_field": out, "target": target, "provenance": provenance}
