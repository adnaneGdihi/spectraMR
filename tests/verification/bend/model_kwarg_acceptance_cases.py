"""The named and live cases of test_bend_model_kwarg_acceptance, gathered once per process.

``NAMED`` puts one route of the law set on a registered model type, each in its own
settings so a snapshot that raises names that key alone. ``live_cases`` reads every top-level
key and child param of every loadable experiments/inprogress arm on the authored side.
kspace_cold_diffusion is out of scope until kwargs step 4c-3 (its readership rows, legacy
fold and refusal hook still decide); ``SCOPED_OUT`` pins that set.
"""

from __future__ import annotations

import functools
import re
from typing import Any

import model_kwarg_acceptance_harness as h
from bend_toolchain import REPO

from tests.utils.corpus import tracked_yamls

IN = "experiments/inprogress"
SCOPED_OUT = frozenset({"kspace_cold_diffusion", "kspace_cold_diffusion_generator"})
#: In scope although it carries a hook: the hook only repeats the constructor's own refusals for
#: the audit, and a refused key still disagrees with the model (``authored_code`` gives -2).
REFUSAL_HOOK_ONLY = frozenset({"classical_recon"})
_DENOISER = {"type": "configurable_unet", "params": {"features": [8, 16]}}


def _node(params: dict[str, Any], type_: str = "configurable_unet") -> dict[str, Any]:
    return {"type": type_, "params": params}


#: name -> (model_type, model_kwargs, settings options, the key, authored code, snapshot code)
NAMED: dict[str, tuple[str, dict, dict, str, str, str]] = {
    "named_param": ("configurable_unet", {"features": [8, 16]}, {}, "features", "M.Accepted{}", "M.Kept{}"),
    "undeclared_on_strict": ("configurable_unet", {"zzz_undeclared": 1}, {}, "zzz_undeclared", "M.Refused{M.TargetSchema{}}", "M.Dropped{True{}}"),
    "read_key": ("latent_diffusion", {"cfg_weights": [1.0]}, {}, "cfg_weights", "M.Accepted{}", "M.Kept{}"),
    "swallowed": ("latent_diffusion_residual_head", {"zzz_undeclared": 1}, {}, "zzz_undeclared", "M.Unverified{}", "M.Kept{}"),
    "moved": ("configurable_unet", {"kan_lr_ratio": 2.0}, {}, "kan_lr_ratio", "M.Refused{M.NewHome{}}", "M.Lifted{True{}}"),
    "moved_scoped": ("disentangled_mri", {"enable_pcgrad": True}, {}, "enable_pcgrad", "M.Refused{M.NewHome{}}", "M.Lifted{True{}}"),
    "renamed": ("cs_mno_operator", {"n_layers": 2}, {}, "n_layers", "M.Refused{M.NewHome{}}", "M.Lifted{True{}}"),
    "renamed_conflict": ("cs_mno_operator", {"n_layers": 2, "num_layers": 3}, {}, "n_layers", "M.Refused{M.NewHome{}}", "M.Raised{}"),
    "child_scalar": ("pilot", {"backbone": "configurable_unet"}, {}, "backbone", "M.Refused{M.NewHome{}}", "M.Lifted{True{}}"),
    "child_flat": ("cold_diffusion", {"denoising_model": {"type": "configurable_unet", "features": [8, 16]}}, {}, "denoising_model", "M.Refused{M.NewHome{}}", "M.Lifted{True{}}"),
    "unbuilt": ("configurable_unet", {"num_res_blocks": 2}, {}, "num_res_blocks", "M.Refused{M.NewHome{}}", "M.Raised{}"),
    "copy_equal_field": ("configurable_unet", {"in_channels": 1}, {}, "in_channels", "M.Refused{M.OwnerBlock{}}", "M.Dropped{False{}}"),
    "copy_different_field": ("configurable_unet", {"in_channels": 3}, {}, "in_channels", "M.Refused{M.OwnerBlock{}}", "M.Raised{}"),
    "copy_of_dc_block": ("cold_diffusion_process", {"dc_weight": 1.0}, {"dc": True}, "dc_weight", "M.Refused{M.OwnerBlock{}}", "M.Dropped{False{}}"),
    "dc_block_owner": ("latent_diffusion", {"train_noise_level": 0.1}, {"dc": True}, "train_noise_level", "M.Refused{M.OwnerBlock{}}", "M.Raised{}"),
    "field_agrees": ("anisotropic_voxel_generator", {"base_channels": 8}, {"base_channels": 8}, "base_channels", "M.Accepted{}", "M.Kept{}"),
    "field_contradicts": ("anisotropic_voxel_generator", {"base_channels": 16}, {"base_channels": 8}, "base_channels", "M.Refused{M.OwnerBlock{}}", "M.Raised{}"),
    "field_contradicts_undeclared": ("configurable_unet", {"base_channels": 16}, {"base_channels": 8}, "base_channels", "M.Refused{M.OwnerBlock{}}", "M.Raised{}"),
    "child_declared": ("cold_diffusion", {"denoising_model": _DENOISER}, {}, "denoising_model.params.features", "M.Accepted{}", "M.Kept{}"),
    "child_undeclared_strict": ("cold_diffusion", {"denoising_model": _node({"zzz_undeclared": 1})}, {}, "denoising_model.params.zzz_undeclared", "M.Refused{M.TargetSchema{}}", "M.Raised{}"),
    "child_swallowed": ("cold_diffusion", {"denoising_model": _node({"zzz_undeclared": 1}, "latent_diffusion_residual_head")}, {}, "denoising_model.params.zzz_undeclared", "M.Unverified{}", "M.Kept{}"),
    "child_forced": ("bald_active_recon", {"backbone": _node({"in_channels": 1})}, {}, "backbone.params.in_channels", "M.Refused{M.ParentSlot{}}", "M.Raised{}"),
    "nested_declared": ("uncertainty_wrapper", {"base": _node({"denoising_model": _DENOISER}, "cold_diffusion")}, {}, "base.params.denoising_model.params.features", "M.Accepted{}", "M.Kept{}"),
    "nested_undeclared": ("uncertainty_wrapper", {"base": _node({"denoising_model": _node({"zzz_undeclared": 1})}, "cold_diffusion")}, {}, "base.params.denoising_model.params.zzz_undeclared", "M.Refused{M.TargetSchema{}}", "M.Raised{}"),
}  # fmt: skip


@functools.cache
def named_settings(name: str) -> Any:
    model_type, kwargs, opts, *_ = NAMED[name]
    return h.settings_for(model_type, kwargs, **opts)


def named_cases() -> list[h.Case]:
    """Every covered key of every named settings, on both surfaces (read live each call)."""
    return [c for name in sorted(NAMED) for c in h.cases_of(name, named_settings(name))]


_MODEL_TYPE = re.compile(r"^\s*model_type:\s*(\w+)", re.M)


def model_types(text: str) -> set[str]:
    return set(_MODEL_TYPE.findall(text))


@functools.cache
def live_cases() -> tuple[h.Case, ...]:
    """Every covered key of every loadable inprogress arm outside ``SCOPED_OUT``, authored."""
    from spectramr.config.settings import TrainingSettings

    rows: list[h.Case] = []
    for path in tracked_yamls(REPO / IN):
        text = path.read_text(errors="ignore")
        if "archive" in path.parts or "model_kwargs:" not in text:
            continue
        if SCOPED_OUT & model_types(text):
            continue
        try:
            settings = TrainingSettings.from_yaml(path)
        except Exception:  # an unloadable arm decides nothing; the load gate owns it
            continue
        if str(settings.model.model_type) not in SCOPED_OUT:
            rows += h.cases_of(str(path.relative_to(REPO)), settings, snapshot=False)
    return tuple(rows)
