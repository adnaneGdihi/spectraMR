"""The sampler keyword arguments of the k-space cold-diffusion generator."""

import logging
from typing import Any

import torch

from spectramr.models.diffusion.kspace_process import DEFAULT_CLIP_REFERENCE

logger = logging.getLogger(__name__)


def _built(self, name: str) -> Any:
    """A setting the constructor assigns unconditionally; absent means a half-built generator."""
    try:
        return getattr(self, name)
    except AttributeError:
        raise AttributeError(
            f"{type(self).__name__}.{name} is not set: the generator was not fully "
            "constructed, so the sampler would run on a copied default instead of the arm's value."
        ) from None


def _sampler_kwargs(
    self, sampler_name: str, steps: int | None, noise_sigma: torch.Tensor | None, batch: int
) -> dict[str, Any]:
    """The kwargs :meth:`sample` builds ``sampler_name`` with; the training host builds from them too."""
    sampler_kwargs = {
        "model": self,
        "num_timesteps": self.num_timesteps,
        "max_acceleration": self.kspace_process.max_accel,
        "center_fraction": self.kspace_process.center_fraction,
        "dc_method": _built(self, "_dc_method"),
        "dc_weight": _built(self, "_dc_weight"),
        "sampling_steps": steps,
    }
    # reverse_mode / reverse_clip_ratio are cold_mri-only knobs; the
    # other samplers' constructors don't accept them, so gate on name.
    if sampler_name == "cold_mri":
        sampler_kwargs["reverse_mode"] = _built(self, "_reverse_mode")
        sampler_kwargs["reverse_clip_ratio"] = _built(self, "_reverse_clip_ratio")
        # The one setting handed on with a default: construct/clip_reference_default owns it.
        sampler_kwargs["clip_reference"] = getattr(self, "_clip_reference", DEFAULT_CLIP_REFERENCE)
        # C6 determinism knobs (issue #1286): the wrapper now declares
        # them, so what the YAML set is what the reverse loop runs with.
        sampler_kwargs["sampler_sigma"] = _built(self, "_sampler_sigma")
        sampler_kwargs["sampler_seed"] = _built(self, "_sampler_seed")
        sampler_kwargs["selection_rule"] = _built(self, "_selection_rule")
        sampler_kwargs["refine_alpha"] = _built(self, "_refine_alpha")
        sampler_kwargs["freeze_from_acceleration"] = _built(self, "_freeze_from_acceleration")
        sampler_kwargs["integrity_check"] = _built(self, "_integrity_check")
        physics = self._reverse_physics
        sampler_kwargs["decay_envelope"] = physics.decay_envelope
        sampler_kwargs["projection"] = physics.projection
        sampler_kwargs["dc_trust"] = physics.dc_trust
        sampler_kwargs["support_radius"] = physics.support_radius
        sampler_kwargs["reverse_dc"] = physics.reverse_dc
        sampler_kwargs["observed_input"] = physics.observed_input
        sampler_kwargs["noise_order"] = physics.noise_order
        # Unlike the training-path bound this one is NOT opt-in --
        # reverse_clip_ratio always has a value, so a ceiling is always
        # built and the domain is always needed. Refuse rather than
        # assume physical (CLAUDE.md #3, issue #1281).
        if self._kspace_log_scaled is None:
            raise ValueError(
                "cold_mri reverse sampling needs kspace_log_scaled, which "
                "was never supplied to this generator. ModelBuilder "
                "injects it from data.processing.enable_log_scaling; pass "
                "kspace_log_scaled explicitly when constructing directly."
            )
        sampler_kwargs["kspace_log_scaled"] = self._kspace_log_scaled
        noise_kw = self._dc_noise_kwargs(noise_sigma, batch)
        if noise_kw:
            sampler_kwargs["measurement_noise_sigma"] = noise_kw["noise_sigma"]
    elif self._dc_noise_kwargs(noise_sigma, batch):
        raise ValueError(
            f"noise_sigma_source: {self.dc_noise_sigma_source} reaches the reverse DC only through the "
            f"cold_mri sampler; {sampler_name!r} would apply the rim estimate instead."
        )
    return sampler_kwargs
