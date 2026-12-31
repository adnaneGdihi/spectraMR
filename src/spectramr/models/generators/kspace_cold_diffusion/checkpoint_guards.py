"""Checkpoint guards and records of the k-space cold-diffusion generator."""

import logging
from typing import Any

import torch
from torch import nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.blocks.kspace_geometry_encoding import (
    KSPACE_GEOMETRY_CHANNELS,
)
from spectramr.models.diffusion.reverse_training import (
    operators_in_training,
)
from spectramr.models.generators.bridge_seats import (
    noise_seat,
)
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    _T_SCALE_MARKER_PREFIX,
    KSPACE_GENERATOR_ARCH_VERSION,
    KSPACE_GENERATOR_ARCH_VERSION_KEY,
    NETWORK_LOG_SCALE_MATCHED_KEY,
    NETWORK_UNITS_MARKER_PREFIX,
    OUTPUT_RESIDUAL_INPUT_KEY,
    OUTPUT_RESIDUAL_NONE_KEY,
)
from spectramr.models.generators.kspace_cold_diffusion.fourier_bridge.network import (
    FourierBridgeNetwork,
)
from spectramr.models.generators.kspace_cold_diffusion.legacy_markers import (
    ARCH_VERSION,
    FACT_VALUES,
    NETWORK_UNITS,
    OUTPUT_RESIDUAL,
    TIMESTEP_SCALE,
    fact_markers,
    unmarked_undeclared_facts,
)
from spectramr.models.generators.kspace_legacy_declaration import (
    declared_marker,
    unmarked_message,
)

logger = logging.getLogger(__name__)


def _refuse_other_arch_version(
    self, module: nn.Module, state_dict: dict, prefix: str, *args: Any
) -> None:
    """Raise on a checkpoint from another generator architecture version."""
    found = state_dict.get(prefix + KSPACE_GENERATOR_ARCH_VERSION_KEY)
    if found is None:
        declared = declared_marker(self, ARCH_VERSION)
        if declared is None:
            raise ConfigurationError(
                unmarked_message(
                    ARCH_VERSION,
                    KSPACE_GENERATOR_ARCH_VERSION_KEY,
                    "an integer",
                    unmarked_undeclared_facts(self, state_dict, prefix),
                )
            )
        found = torch.tensor(int(declared), dtype=torch.long)
        if int(declared) == KSPACE_GENERATOR_ARCH_VERSION:
            state_dict[prefix + KSPACE_GENERATOR_ARCH_VERSION_KEY] = found
    saved = f"v{int(found)}"
    if int(found) != KSPACE_GENERATOR_ARCH_VERSION:
        raise ConfigurationError(
            f"Checkpoint is KSpaceColdDiffusionGenerator architecture {saved}; this "
            f"build is v{KSPACE_GENERATOR_ARCH_VERSION}. v2 replaced the per-real-channel "
            "timestep FiLM with a phase-preserving per-complex-channel gain "
            "(time_proj -> time_gain), conditioned the bottleneck, routed the contrast "
            "embedding into the encoder, and widened every backbone input by "
            f"{2 * KSPACE_GEOMETRY_CHANNELS} k-space geometry channels. The weights "
            "cannot be mapped onto this architecture; retrain the arm."
        )


def _refuse_other_output_residual(
    self, module: nn.Module, state_dict: dict, prefix: str, *args: Any
) -> None:
    """Raise when a checkpoint was trained under the other ``output_residual``."""
    has_input = prefix + OUTPUT_RESIDUAL_INPUT_KEY in state_dict
    if has_input and prefix + OUTPUT_RESIDUAL_NONE_KEY in state_dict:
        raise ConfigurationError(
            "Checkpoint carries both output_residual markers (input and none); it cannot "
            "say which quantity its backbone learned. Retrain the arm."
        )
    has_none = prefix + OUTPUT_RESIDUAL_NONE_KEY in state_dict
    if self._residual_owner_marked and not has_input and not has_none:
        raise ConfigurationError(
            "Checkpoint predates output_residual on kspace_former: its trunk added the "
            "input itself and it carries no residual marker. It cannot be loaded into "
            "this build; retrain the arm."
        )
    if not has_input and not has_none:
        saved = declared_marker(self, OUTPUT_RESIDUAL)
        if saved is None:
            raise ConfigurationError(
                unmarked_message(
                    OUTPUT_RESIDUAL,
                    f"{OUTPUT_RESIDUAL_INPUT_KEY} or {OUTPUT_RESIDUAL_NONE_KEY}",
                    list(FACT_VALUES[OUTPUT_RESIDUAL]),
                    unmarked_undeclared_facts(self, state_dict, prefix),
                )
            )
        key = OUTPUT_RESIDUAL_INPUT_KEY if saved == "input" else OUTPUT_RESIDUAL_NONE_KEY
        state_dict[prefix + key] = torch.ones(1)
    else:
        saved = "input" if has_input else "none"
    if saved != self.output_residual:
        raise ConfigurationError(
            f"Checkpoint was trained with output_residual={saved!r}; this model is built "
            f"with output_residual={self.output_residual!r}. The backbone learned a "
            "different quantity (a prediction against a correction); retrain the arm or "
            "declare the checkpoint's value."
        )


def _refuse_other_network_units(
    self, module: nn.Module, state_dict: dict, prefix: str, *args: Any
) -> None:
    """Raise when a checkpoint's backbone read k-space in other units."""
    found = fact_markers(state_dict, prefix, NETWORK_UNITS_MARKER_PREFIX)
    if not found:
        saved = declared_marker(self, NETWORK_UNITS)
        if saved is None:
            raise ConfigurationError(
                unmarked_message(
                    NETWORK_UNITS,
                    f"{NETWORK_UNITS_MARKER_PREFIX}<value>",
                    list(FACT_VALUES[NETWORK_UNITS]),
                    unmarked_undeclared_facts(self, state_dict, prefix),
                )
            )
        state_dict[prefix + NETWORK_UNITS_MARKER_PREFIX + saved] = torch.ones(1)
    else:
        saved = found[0] if len(found) == 1 else str(found)
    if saved != noise_seat(self.seat_plan):
        raise ConfigurationError(
            f"Checkpoint was trained with network_kspace_units={saved!r}; this model is "
            f"built with {self.network_kspace_units!r}. The backbone learned another input "
            "scale; retrain the arm or declare the checkpoint's value."
        )


def _refuse_other_network_log_scale(
    self, module: nn.Module, state_dict: dict, prefix: str, *args: Any
) -> None:
    """Raise when a checkpoint's backbone was trained under the other ``network_log_scale``."""
    marked = prefix + NETWORK_LOG_SCALE_MATCHED_KEY in state_dict
    saved = "matched" if marked else "unmatched"
    if saved != self.network_log_scale:
        raise ConfigurationError(
            f"Checkpoint was trained with network_log_scale={saved!r}; this model is built with "
            f"{self.network_log_scale!r}. The backbone learned another input and output scale; "
            "retrain the arm in a fresh output directory or declare the checkpoint's value."
        )


def _refuse_mismatched_timestep_scale(
    self, module: nn.Module, state_dict: dict, prefix: str, *args: Any
) -> None:
    """Raise when a checkpoint was trained under another timestep scale (#2315)."""
    found = fact_markers(state_dict, prefix, _T_SCALE_MARKER_PREFIX)
    if len(found) > 1:
        raise ValueError(f"Checkpoint carries more than one timestep-scale marker: {found}.")
    if found:
        saved = found[0]
    else:
        saved = declared_marker(self, TIMESTEP_SCALE)
        if saved is None:
            raise ConfigurationError(
                unmarked_message(
                    TIMESTEP_SCALE,
                    f"{_T_SCALE_MARKER_PREFIX}<value>",
                    list(FACT_VALUES[TIMESTEP_SCALE]),
                    unmarked_undeclared_facts(self, state_dict, prefix),
                )
            )
        state_dict[prefix + _T_SCALE_MARKER_PREFIX + saved] = torch.ones(1)
    if saved != self._timestep_embedding_scale:
        raise ValueError(
            f"Checkpoint was trained with timestep_embedding_scale={saved!r} but this "
            f"model is built with {self._timestep_embedding_scale!r}. The time "
            "embedding codes differ, so the loaded time_mlp would condition on the "
            "wrong rungs. Set model.model_kwargs.timestep_embedding_scale to "
            f"{saved!r}, or start the run fresh."
        )


def applied_record(self) -> dict[str, Any]:
    """The network seat as constructed: the bridge's record, or the non-bridge backbone."""
    if isinstance(self.backbone, FourierBridgeNetwork):
        return {"bridge": "fourier", **self.backbone.applied_record()}
    return {"bridge": "none", "backbone": type(self.backbone).__name__}


def provenance_record(self) -> dict[str, Any]:
    """The residual the model applies, with the operators and estimates that run beside it."""
    record: dict[str, Any] = {
        "output_residual": self.output_residual,
        "train_reverse_operators": self._train_reverse_operators,
        "operators_in_training": sorted(operators_in_training(self)),
    }
    estimate = getattr(self.kspace_process, "measurement_estimate_record", None)
    if callable(estimate):
        record["measurement_estimate"] = estimate()
    if self.dc_layer is not None and hasattr(self.dc_layer, "floor"):
        record["wiener_floor"] = self.dc_layer.floor
    return record


def network_kspace_units(self) -> str:
    """The bridge's noise-unit seat, read from the plan."""
    return noise_seat(self.seat_plan)


def last_reverse_stats(self) -> dict[str, Any] | None:
    """What the last :meth:`sample` call's reverse loop ran, or ``None``.

    ``terminal_timestep_called`` is the lowest timestep the model was
    actually invoked at. It is NOT the tail of the schedule: an inert step
    is skipped, and on a ladder whose ``mask(0)`` is all-ones the t=0 step is
    always inert, so the rung that IS R=1 is scheduled and never evaluated
    (#2067). This reflects the LAST ``sample`` call, which under chunked
    validation is the last chunk and under a validation ensemble the last
    member. Both replay the same schedule -- chunks split the batch, members
    differ only in the C6 noise stream -- so the three numbers agree across
    them and the record is not order-dependent. ``decay_unfitted`` counts
    samples, so the chunked validation loop sums it across chunks.
    """
    return self._last_reverse_stats


def sampler_sigma(self) -> float:
    """C6 reverse-step noise scale the ``cold_mri`` sampler runs with.

    0 means the reverse loop is deterministic. Public so the validation
    ensemble can check the RESOLVED sampler is stochastic before drawing N
    members (the schema checks the declaration; this is the other half).
    """
    return self._sampler_sigma


def sampler_seed(self) -> int | None:
    """Seed of the dedicated reverse-step noise generator (``None`` = entropy)."""
    return self._sampler_seed


def inference_only_operators(self) -> frozenset[str]:
    """The per-call sampler operators this generator's reverse loop applies and its
    training forward never does; the reverse physics reaches only ``cold_mri``."""
    from spectramr.models.diffusion.reverse_operators import (
        engaged_operators,
        inference_only_operators,
        trained_operators,
    )

    if self._sampler_name != "cold_mri":
        return frozenset()
    return inference_only_operators(
        engaged_operators(self._reverse_physics, str(self._dc_method), self._sampler_sigma),
        trained_operators(self._train_reverse_operators),
    )


def name(self) -> str:
    return "kspace_cold_diffusion"
