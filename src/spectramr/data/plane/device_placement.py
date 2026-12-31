"""Where a loader's transform chain runs, decided from the walked chain and the config.

The metadata readers stay on the host (they read files), every other stage goes to the device, and
a chain the device cannot run stays whole on the host with the reason in its
:class:`ChainPlacement`. No dataset exists yet; ``device_chain.mount_chain`` adds what only the
built loader shows.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from spectramr.core.device_backend.cuda import CudaBackend
from spectramr.core.native_extension import extension_submodule
from spectramr.data.chain.stages import StagePlacement
from spectramr.data.plane._native import native
from spectramr.data.plane.compose import Compose
from spectramr.data.plane.device_batch import collate_refusal
from spectramr.data.plane.device_steps import is_torch_step

logger = logging.getLogger(__name__)

__all__ = ["NEEDS", "USER", "ChainPlacement", "place_chain", "refused_stages"]

#: Who asks ``spectramr_io`` for the chain, and the names it needs there.
USER = "the device transform chain (data on an accelerator)"
NEEDS = ("run_chain", "chain_input", "PlaneKey")


@dataclass(frozen=True)
class ChainPlacement:
    """Where one role's chain runs; ``chain_device`` is a device type, or ``cpu (<reason>)``."""

    chain_device: str
    host_stages: tuple[str, ...]
    device_stages: tuple[str, ...] = ()

    @property
    def on_device(self) -> bool:
        return bool(self.device_stages)

    def stamp(self) -> dict[str, Any]:
        return {
            "chain_device": self.chain_device,
            "host_stages": list(self.host_stages),
            "device_stages": list(self.device_stages),
        }

    def refused(self, role: str, reason: str) -> ChainPlacement:
        """The whole chain on the host for ``reason``, with the one warning a run logs for it."""
        logger.warning("[data] the %s transform chain runs on the CPU: %s", role, reason)
        return ChainPlacement(f"cpu ({reason})", self.host_stages + self.device_stages)


def _names(transforms: Sequence[Any]) -> tuple[str, ...]:
    return tuple(type(t).__name__ for t in transforms)


def refused_stages(transforms: Sequence[Any]) -> list[str]:
    """The members no device chain runs, each once, in chain order; of a composite, its members."""
    out: list[str] = []
    for member in transforms:
        if is_torch_step(member):
            continue
        try:
            native.ChainCursor(Compose([member]), 0, 0, ["0"], [0])
        except NotImplementedError:
            nested = getattr(member, "transforms", None) or getattr(member, "transforms_dict", ())
            # A torch step inside a composite has no device form there, so the composite is named.
            out += refused_stages(list(nested)) or [type(member).__name__]
    return list(dict.fromkeys(out))


def place_chain(steps: Sequence[Any], role: str, *, device: Any, data_config: Any, patch: Any):
    """The :class:`ChainPlacement` of the ``walk_chain`` ``steps`` of ``role`` for the run device.

    ``device`` is the run's resolved device, None when the caller has none (an audit). A run on the
    CPU keeps today's chain and logs nothing.
    """
    from spectramr.data.collation.strategy_selector import loader_collation

    host = [t for s in steps if s.placement is StagePlacement.METADATA for t in s.transforms]
    rest = [t for s in steps if s.placement is not StagePlacement.METADATA for t in s.transforms]
    everything = ChainPlacement("cpu", _names(host + rest))
    if device is None:
        return replace(everything, chain_device="cpu (no run device was given to this build)")
    kind = torch.device(device).type
    if kind == "cpu" or not rest:
        return everything
    if kind != CudaBackend.device_type:
        return everything.refused(role, f"spectramr_io has no {kind} stages")
    mode = data_config.precision.mode
    if mode != "single":
        return everything.refused(role, f"data.precision.mode {mode}")
    refusal = collate_refusal(*loader_collation(data_config, role, patch))
    if refusal is not None:
        return everything.refused(role, refusal)
    extension_submodule(USER, "gpu_chain", NEEDS)
    extension_submodule(USER, "gpu", ("take",))
    stages = refused_stages(rest)
    if stages:
        return everything.refused(role, f"no device form of {', '.join(stages)}")
    return ChainPlacement(kind, _names(host), _names(rest))
