"""What every calibration operation does with its certificate: the provenance and the output state."""

from collections.abc import Mapping
from typing import Any

import torch

from spectramr.core.module_utils import strip_wrapper_prefixes
from spectramr.core.validation_fingerprint import checksum_parameters
from spectramr.infrastructure.checkpoint_ops.runner_io import manifest_sha256
from spectramr.infrastructure.checkpoint_ops.types import OperationContext
from spectramr.infrastructure.checkpointing.payload import RunState
from spectramr.infrastructure.checkpointing.restore import part_state


def provenance_of(
    ctx: OperationContext, *, weight_part: str, seed: int | None, **extra: Any
) -> dict[str, Any]:
    """Weights hash (of the model as loaded), calibration manifest hash and the knobs that fix the draw.

    Host-side once per run; one device-to-host copy of the weights.
    """
    return {
        "weights_sha256": checksum_parameters(ctx.model, list(ctx.model.state_dict())),
        "weight_part": weight_part,
        "seed": seed,
        "calibration_manifest_sha256": manifest_sha256("calibration", ctx.settings),
        **extra,
    }


def state_with_certificate(
    source: RunState,
    name: str,
    certificate: Mapping[str, Any],
    provenance: Mapping[str, Any],
    ops: Mapping[str, torch.Tensor] | None = None,
) -> RunState:
    """``source`` plus ``manifest.certificates.<name>`` (and ``ops[name]`` when given); the weights are untouched."""
    manifest = source["meta"]["manifest"]
    certificates = {
        **manifest.get("certificates", {}),
        name: {**certificate, "provenance": dict(provenance)},
    }
    out_ops = {**source.get("ops", {}), **({name: dict(ops)} if ops else {})}
    state = {
        **source,
        "meta": {**source["meta"], "manifest": {**manifest, "certificates": certificates}},
    }
    if out_ops:
        state["ops"] = out_ops
    return state  # type: ignore[return-value]


def refuse_unsupported_inputs(ctx: OperationContext) -> None:
    """A calibration operation applies no adapter chain and no conditioning; a producer declaring one raises, naming the key."""
    settings = ctx.settings
    if getattr(settings, "adapters", None) is not None:
        raise ValueError(
            "calibration operations do not support `adapters:` (pre-model adapter chains); "
            "the producer declares one, so calibrate it through the strategy path."
        )
    conditioning = getattr(getattr(settings, "model", None), "conditioning", None)
    if conditioning is not None and getattr(conditioning, "enabled", False):
        raise ValueError(
            "calibration operations do not support `model.conditioning` (field/contrast "
            f"conditioning sources {list(conditioning.sources)}); the loader would not feed them."
        )


def source_part(ctx: OperationContext, index: int, part: str) -> dict[str, torch.Tensor]:
    """The state dict of ``part`` of source ``index``, wrapper prefixes stripped, without touching the model."""
    return strip_wrapper_prefixes(part_state(ctx.sources[index], part, source=ctx.source_paths[index]))
