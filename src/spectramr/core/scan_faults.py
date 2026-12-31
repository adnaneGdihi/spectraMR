"""The faults of a scan as numbers: one strength per name, in the unit its row states, and whether it is
known. A fault nobody measured is unknown, never zero: read ``fault_known`` before ``fault_strength``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import torch

__all__ = [
    "FAULTS",
    "FAULT_NAMES",
    "MOTION_STEPS",
    "Fault",
    "decode_strength",
    "encode_strength",
    "fault_vectors",
]


class Fault(NamedTuple):
    """``scale`` is a size that matters in practice: it brings the strengths of all faults to order 1."""

    unit: str
    scale: float
    meaning: str


#: The names of ``data.scanner_twin.corrects``, in their order; the order of every fault vector.
FAULTS: dict[str, Fault] = {
    "motion": Fault("mm", 2.0, "rms displacement over the scan at 50 mm from the isocentre"),
    "gradient_delay": Fault("us", 3.0, "largest delay of an axis"),
    "eddy": Fault("1", 0.005, "sum of the amplitudes"),
    "gradient_nonlinearity": Fault("mm", 2.0, "largest displacement in the object"),
    "b0": Fault("Hz", 30.0, "rms off-resonance in the object"),
    "b1": Fault("1", 0.1, "rms deviation of the transmit field from nominal in the object"),
    "receive_bias": Fault("1", 0.3, "standard deviation over mean of the receive shading left in the image"),
    "concomitant": Fault("1/T", 1.0, "inverse field, to which the concomitant field is proportional"),
    "t2star": Fault("Hz", 10.0, "rms spread of the off-resonance across a voxel in the object"),
    "noise": Fault("1", 0.1, "noise of an image voxel over the mean signal of the object"),
    "undersampling": Fault("1", 0.75, "share of the acquired matrix that is not sampled"),
    "resolution": Fault("1", 1.0, "acquired voxel over that of the target, minus 1"),
    "digitiser": Fault("1", 0.01, "rounding step over full scale, plus the share of the peak beyond it"),
    "artefacts": Fault("1", 1.0, "sum of severities, and of tones and spikes over the noise of a sample"),
    "physiology": Fault("1", 1.0, "1 where the patient breathes or beats during the scan"),
    "drift": Fault("Hz", 10.0, "largest change of the field since the shim"),
    "echo": Fault("samples", 3.0, "largest shift of the echo from the centre of k-space"),
    "gradient_scale": Fault("1", 0.01, "largest relative error of the gradients' strength"),
    "receive_band": Fault("1", 0.1, "largest loss of signal inside the readout's band"),
}  # fmt: skip
FAULT_NAMES: tuple[str, ...] = tuple(FAULTS)
#: Poses a motion path is resampled to, over the scan.
MOTION_STEPS = 32


def _scales(like: torch.Tensor) -> torch.Tensor:
    return like.new_tensor([row.scale for row in FAULTS.values()])


def encode_strength(strength: torch.Tensor) -> torch.Tensor:
    """``[..., F]`` strengths as numbers of order 1: linear for small faults, logarithmic for large."""
    return torch.asinh(strength / _scales(strength))


def decode_strength(code: torch.Tensor) -> torch.Tensor:
    """The inverse of :func:`encode_strength`."""
    return torch.sinh(code) * _scales(code)


def fault_vectors(
    found: Mapping[str, float | torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(strength, known)`` ``[F]`` float32: a name missing from ``found`` is unknown."""
    if unknown := sorted(set(found) - set(FAULTS)):
        raise ValueError(f"faults {unknown} are not of {FAULT_NAMES}")
    # The numbers go to the device in one copy; a tensor stays where it was computed.
    numbers = [0.0 if isinstance(v := found.get(n, 0.0), torch.Tensor) else v for n in FAULTS]
    table = torch.tensor([numbers, [float(n in found) for n in FAULTS]], device=device)
    strength, known = table.unbind()
    computed = [(i, v) for i, n in enumerate(FAULTS) if isinstance(v := found.get(n), torch.Tensor)]
    if computed:
        at, values = zip(*computed, strict=True)
        strength[list(at)] = torch.stack([v.to(strength).reshape(()) for v in values])
    return strength, known
