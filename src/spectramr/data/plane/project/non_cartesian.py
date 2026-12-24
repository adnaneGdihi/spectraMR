"""``NonCartesianSimulationTransform`` as a Rust stage (``transforms::project::non_cartesian``). The NUFFT is ``kernels::nufft`` with the owner's
``torchkbnufft`` defaults, so the images agree within a named tolerance, not bitwise. The noise is
drawn from the sample's Philox stream (the owner: torch's global generator), equal in distribution
only. The pattern is validated at construction (the owner's error, raised there at apply).
``nufft_backend`` is checked and recorded; the plane runs ``kernels::nufft`` whatever it names."""

from __future__ import annotations

from typing import Any

from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.infrastructure.physics.nufft import dispatch as nufft_dispatch


class NonCartesianSimulationTransform(NativeStage, Transform):
    _plane_stage = "NonCartesianSimulationTransform"

    def __init__(
        self,
        pattern: str = "spiral",
        im_size: tuple[int, int] | None = None,
        acceleration: float = 4.0,
        enable_noise: bool = False,
        noise_level: float = 0.0,
        nufft_backend: str = "native",
        **kwargs: Any,
    ) -> None:
        if kwargs:
            # The owner forwards these to both Transform and the trajectory generator, which
            # raises TypeError on any of them at apply.
            raise ValueError(
                f"NonCartesianSimulationTransform on the plane takes no extra keywords; got "
                f"{sorted(kwargs)}"
            )
        super().__init__()
        nufft_dispatch.check(nufft_backend)
        self.nufft_backend = nufft_backend
        self.pattern = pattern
        self.im_size = im_size
        self.acceleration = acceleration
        self.enable_noise = enable_noise
        self.noise_level = noise_level
        self._im_size = None if im_size is None else tuple(int(v) for v in im_size)
        self._native_core = native.NonCartesianCore(pattern, float(acceleration))

    def applied_record(self) -> dict[str, object]:
        """The plane runs ``kernels::nufft`` whatever ``data.nufft_backend`` names."""
        return {"nufft_backend": {"declared": self.nufft_backend, "applied": "native"}}

    def _plane_options(self) -> dict[str, object]:
        return {
            "acquisitions": self._native_core,
            "im_size": self._im_size,
            "enable_noise": self.enable_noise,
            "noise_level": self.noise_level,
        }
