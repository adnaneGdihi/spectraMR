"""The ``"child"`` records of ``MODEL_KWARG_RELOCATIONS``: the flat spellings child nodes replaced.

One record per legacy key and scope. A key that is also the new slot's name binds only a value
that is not a mapping (``when="scalar"``) or only a flat mapping (``when="flat"``); the ``"*"`` record moves every key a constructor does
not name into the slot's params. The table (``model_kwarg_relocation_table``) merges these in.
"""

from __future__ import annotations

from typing import Literal

from spectramr.infrastructure.builders.model_kwarg_relocation_record import REST_KEY, Relocation

__all__ = ["CHILD_ENTRIES", "KERNEL"]



def _child(
    paths: tuple[str, ...],
    models: tuple[str, ...],
    reason: str,
    when: Literal["", "scalar", "flat"] = "",
) -> Relocation:
    return Relocation(paths, "child", "2026-11-23", reason, models, when)


_ALIASES = ("loupe", "pilot", "bald_active_recon", "scas", "diffusion")
_PNP = ("cs_pnp_unet_sense",)
_DENOISERS = (
    "laplace_diffusion",
    "laplace_diffusion_generator",
    "rician_diffusion",
    "rician_diffusion_generator",
    "score_based_diffusion",
    "score_based_diffusion_generator",
    "cold_diffusion",
    "chi_square_diffusion",
)
_CF = ("counterfactual_healthy",)
_LATENT_HEAD = ("latent_diffusion_residual_head",)
_UNCERTAINTY = ("uncertainty_wrapper",)
_BASE_WRAPPERS = ("symbolic_regression_wrapper", "reflexion_reconstruction")
_PGGS = ("pggs_pipeline",)
_BRIDGES = ("sense_bridge_patchgan", "sense_bridge_patchgan_conditioned")
_POSTERIOR = ("posterior_direction_head",)
KERNEL = ("kernel_prediction_denoiser",)
_KCD = ("kspace_cold_diffusion",)
_PROCESS_KNOBS = (
    "forward_noise_sigma",
    "forward_noise_schedule",
    "num_spokes",
    "samples_per_spoke",
    "density_compensation",
    "num_interleaves",
    "num_turns",
    "samples_per_interleave",
    "trajectory_extent",
    "least_squares_iterations",
)
_BOTH = "the old constructor forwarded the leftover keys to both child networks"
_ONE = "the old constructor forwarded the leftover keys to the kernel network"


def _posterior(name: str) -> Relocation:
    return _child((f"mean.params.{name}", f"direction.params.{name}"), _POSTERIOR, _BOTH)


CHILD_ENTRIES: dict[str, Relocation | tuple[Relocation, ...]] = {
    "backbone": (
        _child(
            ("backbone.type",),
            (*_ALIASES, *_PNP),
            "the backbone is a child node, {type, params}",
            when="scalar",
        ),
        _child(
            ("backbone",),
            _LATENT_HEAD,
            "the backbone is a child node, {type, params}",
            when="flat",
        ),
    ),
    "base_model_name": _child(("base.type",), _CF, "the wrapped generator is a child node"),
    "backbone_kwargs": _child(
        ("backbone.params.*",), _PNP, "the backbone's kwargs are the node's params"
    ),
    REST_KEY: (
        _child(
            ("backbone.params.{key}",),
            _ALIASES,
            "the old wrapper forwarded every key it did not name to the backbone",
        ),
        _child(
            ("base.params.{key}",),
            _UNCERTAINTY,
            "the old wrapper forwarded every key it did not name to the base model",
        ),
    ),
    "base_model_type": _child(
        ("base.type",), (*_UNCERTAINTY, *_BASE_WRAPPERS), "the wrapped generator is a child node"
    ),
    "base_model_kwargs": (
        _child(("base.params.*",), _CF, "the wrapped generator's kwargs are the node's params"),
        _child(
            ("base.params.*",),
            _BASE_WRAPPERS,
            "the wrapped generator's kwargs are the node's params",
        ),
    ),
    "pags_model": _child(("pags",), _PGGS, "the representation is a child node, {type, params}"),
    "lpd_model": _child(("lpd",), _PGGS, "the refinement diffusion is a child node"),
    "denoising_model": _child(
        ("denoising_model",),
        _DENOISERS,
        "the inner denoiser is a child node, {type, params}",
        when="flat",
    ),
    "inner_critic": _child(
        ("critic.type",), _BRIDGES, "the critic applied after the bridge is a child node"
    ),
    "critic_kwargs": _child(
        ("critic.params.*",), _BRIDGES, "the critic's kwargs are the node's params"
    ),
    "mean_model_type": _child(("mean.type",), _POSTERIOR, "the mean network is a child node"),
    "direction_model_type": _child(
        ("direction.type",), _POSTERIOR, "the direction network is a child node"
    ),
    "kernel_model_type": _child(("kernel.type",), KERNEL, "the kernel network is a child node"),
    "features": (
        _posterior("features"),
        _child(("kernel.params.features",), KERNEL, _ONE),
    ),
    "attention_type": (
        _posterior("attention_type"),
        _child(("kernel.params.attention_type",), KERNEL, _ONE),
    ),
    "feature_domain": _posterior("feature_domain"),
    "kspace_process_type": _child(("process.type",), _KCD, "the forward process is a child node"),
    **{
        knob: _child(
            (f"process.params.{knob}",), _KCD, "the forward process's knobs are the node's params"
        )
        for knob in _PROCESS_KNOBS
    },
}
