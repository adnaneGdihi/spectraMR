"""The precision loaded data is held in, decided once per run.

``data.precision.mode`` selects it: ``single`` (default: float32 / complex64), ``double``
(float64 / complex128), ``half`` (float16 for real data; complex stays complex64, torch has
no usable half complex) or ``header`` (whatever floating dtype the file stores, so a float64
or float16 file keeps its precision). Integer and boolean data are never cast here; where a
reader must turn integers into floats (a DICOM rescale), :meth:`PrecisionPlan.float_dtype`
names the target. Every reader casts through the active plan, and
:meth:`PrecisionPlan.check` is the test that a tensor delivered downstream still carries it.

That mode is the HELD precision, what persists between steps. The COMPUTE precision is what
the transform chain and its FFTs work in: the training precision a run declares through
:func:`declare_compute`, or, for data-only use with none declared, float64 for ``double``
and float32 otherwise. The chain lifts held data narrower than compute once at its entry and
narrows it once at its exit (``data/chain_precision.py``); nothing casts in between.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

MODES = ("single", "double", "half", "header")
_REAL = {"single": torch.float32, "double": torch.float64, "half": torch.float16}
_COMPLEX = {"single": torch.complex64, "double": torch.complex128, "half": torch.complex64}
_COMPUTE = {torch.float32: torch.complex64, torch.float64: torch.complex128}
_KSPACE_KEYS = frozenset({"kspace", "masked_kspace"})
_PAIR_KEYS = frozenset({"input", "target"})
_NUMPY = {
    torch.float16: np.float16,
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.complex64: np.complex64,
    torch.complex128: np.complex128,
}


@dataclass(frozen=True)
class PrecisionPlan:
    """Which floating and complex dtype the data layer holds; see the module docstring."""

    mode: str = "single"
    #: ``None`` is data-only use: float64 for ``double``, float32 otherwise.
    compute: torch.dtype | None = None
    #: ``half`` only: the keys served as complex k-space, which arrive as float16 pairs.
    served_complex: frozenset[str] = frozenset()
    #: ``half`` only: whether the loader normalizes k-space (float16 refuses raw units).
    kspace_normalized: bool = False

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"data.precision.mode={self.mode!r}; allowed: {list(MODES)}")
        if self.compute is None:
            object.__setattr__(
                self, "compute", torch.float64 if self.mode == "double" else torch.float32
            )
        if self.compute not in _COMPUTE:
            raise ValueError(f"compute precision {self.compute}; allowed: {list(_COMPUTE)}")

    @property
    def compute_complex(self) -> torch.dtype:
        return _COMPUTE[self.compute]

    def compute_dtype(self, dtype: torch.dtype) -> torch.dtype:
        """The compute dtype of a floating or complex ``dtype`` (others unchanged)."""
        if dtype.is_complex:
            return self.compute_complex
        return self.compute if dtype.is_floating_point else dtype

    def target(self, dtype: torch.dtype) -> torch.dtype:
        """The dtype data stored as ``dtype`` is held in (integers and booleans unchanged)."""
        if self.mode == "header" or not (dtype.is_floating_point or dtype.is_complex):
            return dtype
        return (_COMPLEX if dtype.is_complex else _REAL)[self.mode]

    def float_dtype(self, stored: torch.dtype = torch.float32) -> torch.dtype:
        """The real dtype for values a reader computes as floats from ``stored`` data."""
        if self.mode == "header":
            return stored if stored.is_floating_point else torch.float32
        return _REAL[self.mode]

    def cast(self, tensor: torch.Tensor) -> torch.Tensor:
        target = self.target(tensor.dtype)
        return tensor if target == tensor.dtype else tensor.to(target)

    def cast_array(self, array: np.ndarray) -> np.ndarray:
        if array.dtype.kind not in "fc":
            return array
        target = _NUMPY[self.target(torch.from_numpy(np.empty(0, array.dtype)).dtype)]
        return array if array.dtype == target else array.astype(target)

    def as_float(self, tensor: torch.Tensor) -> torch.Tensor:
        """A REAL tensor (integer or floating) as the float it is held in; ``.float()`` in single mode."""
        if tensor.is_complex():
            raise TypeError(f"as_float takes real data; got {tensor.dtype} (use cast)")
        return tensor.to(self.float_dtype(tensor.dtype))

    def complex_from_pair(self, pair: torch.Tensor) -> torch.Tensor:
        """A real tensor with a trailing (real, imag) axis as the complex tensor it is held in.

        torch has no usable half complex, so a float16 pair becomes complex64.
        """
        real = self.as_float(pair)
        if real.dtype == torch.float16:
            real = real.float()
        return torch.view_as_complex(real.contiguous())

    def complex_dtype(self, stored_real: torch.dtype) -> torch.dtype:
        """The complex dtype for values built from real and imaginary parts stored as ``stored_real``."""
        double = self.float_dtype(stored_real) == torch.float64
        return torch.complex128 if double else torch.complex64

    def coordinate_dtype(self, stored: torch.dtype) -> torch.dtype:
        """Trajectory coordinates: float64 when the plan holds float64, else float32 (never half)."""
        return torch.float64 if self.float_dtype(stored) == torch.float64 else torch.float32

    @property
    def casts_down_at_entry(self) -> bool:
        """``double`` read for a float32 run: the chain entry casts once to compute."""
        return self.mode == "double" and self.compute == torch.float32

    def served(self, stored: torch.dtype) -> torch.dtype:
        """The dtype the loader serves data stored as ``stored`` in: held, or compute after a down-cast."""
        want = self.target(stored)
        return self.compute_dtype(want) if self.casts_down_at_entry else want

    def check(self, tensor: torch.Tensor, stored: torch.dtype, where: str) -> None:
        """Raise when ``tensor`` no longer has the dtype this plan serves data stored as ``stored``."""
        want = self.served(stored)
        if tensor.dtype != want:
            raise TypeError(
                f"{where}: data.precision.mode={self.mode!r} serves {stored} data as {want}, "
                f"but the tensor is {tensor.dtype}; a step after the read changed its precision"
            )

    def provenance(self) -> dict[str, Any]:
        header = self.mode == "header"
        return {
            "mode": self.mode,
            "real": "as stored" if header else str(_REAL[self.mode]),
            "complex": "as stored" if header else str(_COMPLEX[self.mode]),
            "compute_real": str(self.compute),
            "compute_complex": str(self.compute_complex),
            "chain_entry_cast": "float64->float32, once" if self.casts_down_at_entry else None,
            "complex_held_as": "float16 channel pair, rebuilt on the device"
            if self.mode == "half"
            else None,
        }


def numpy_dtype(dtype: torch.dtype) -> type:
    """The NumPy scalar type of a floating or complex torch dtype."""
    return _NUMPY[dtype]


def torch_dtype(dtype: np.dtype | type) -> torch.dtype:
    """The torch dtype of a NumPy dtype, without allocating data."""
    return torch.from_numpy(np.empty(0, dtype)).dtype


_active = PrecisionPlan()
_declared_compute: torch.dtype | None = None


def declare_compute(dtype: torch.dtype | None) -> None:
    """Set the compute dtype a run's training precision gives the chain (``None``: data-only)."""
    global _declared_compute
    PrecisionPlan(compute=dtype)  # validates the dtype
    _declared_compute = dtype


def declared_compute() -> torch.dtype | None:
    """The compute dtype a run declared, or ``None`` when none is declared (data-only)."""
    return _declared_compute


def refuse_unnormalized_half_kspace(data_config: Any) -> None:
    """Raise for ``half`` when the loader serves k-space that is not normalized.

    float16 tops out at 65504 and goes subnormal below 6.1e-5: raw-unit k-space either
    overflows or flushes its outer band to zero (measurements in the "Data precision" docs).
    """
    if data_config.precision.mode != "half":
        return
    if data_config.domain.output != "kspace":
        return
    from spectramr.data.chain.normalization_plan import NormalizationPlan

    if NormalizationPlan.from_config(data_config).domain == "kspace":
        return
    raise ValueError(
        "data.precision.mode='half' with data.domain.output='kspace' and no k-space "
        "normalization: float16 overflows or flushes raw-unit k-space. Enable "
        "data.processing.enable_kspace_normalization, or use data.precision.mode='single'."
    )


def plan_for(data_config: Any) -> PrecisionPlan:
    """The plan of ``data.precision`` with the declared compute dtype, or the data-only one."""
    refuse_unnormalized_half_kspace(data_config)
    mode = data_config.precision.mode
    if mode != "half":
        return PrecisionPlan(mode, _declared_compute)
    from spectramr.data.chain.normalization_plan import NormalizationPlan

    kspace_output = data_config.domain.output == "kspace"
    return PrecisionPlan(
        mode,
        _declared_compute,
        served_complex=_KSPACE_KEYS | (_PAIR_KEYS if kspace_output else frozenset()),
        kspace_normalized=NormalizationPlan.from_config(data_config).domain == "kspace",
    )


def precision_options(plan: PrecisionPlan) -> list[tuple[str, Any]]:
    """The ``precision`` and ``compute`` options a plane dataset passes its ``DatasetIndex``."""
    return [
        ("precision", plan.mode),
        ("compute", None if plan.compute is None else str(plan.compute)),
    ]


def require_device_lift_route(where: str) -> None:
    """Raise under ``half`` on a route whose batches skip ``lift_on_device``.

    The training step and validation staging run the device hook (``data/collation/device_lift.py``) which lifts float16 and
    rebuilds complex from its float16 pairs; a route that skips it would feed the model held data.
    """
    if _active.mode == "half":
        raise RuntimeError(
            f"{where} does not run the device lift (lift_on_device), so it would receive "
            "float16 data and complex k-space held as float16 pairs; data.precision.mode='half' "
            "is served only by training and validation today. Use data.precision.mode='single'."
        )


def configure_precision(plan: PrecisionPlan) -> None:
    """Set the plan every reader of this process casts through (the director calls this once)."""
    global _active
    _active = plan


def active_precision() -> PrecisionPlan:
    return _active


def apply_precision(data_config: Any) -> dict[str, Any]:
    """Configure this process from ``data.precision`` and return the provenance stamp."""
    plan = plan_for(data_config)
    configure_precision(plan)
    return plan.provenance()


__all__ = [
    "MODES",
    "PrecisionPlan",
    "active_precision",
    "apply_precision",
    "configure_precision",
    "declare_compute",
    "numpy_dtype",
    "plan_for",
    "refuse_unnormalized_half_kspace",
    "require_device_lift_route",
    "torch_dtype",
]
