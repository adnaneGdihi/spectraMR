"""Shared config parsing and verdict helpers for the schedule-certification witnesses.

Split out of :mod:`schedule_certification_checks` in the Wave 0 exit-criterion
work (#1400): that module was 534 LOC against the 300 ceiling (NN20). It holds no
witnesses itself -- the five are in :mod:`schedule_nesting_checks` and
:mod:`schedule_allocation_checks`, and ``schedule_certification_checks`` remains
as the facade the tests import through.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr.infrastructure.physics.bounded_cache import BoundedLRUCache
from spectramr.infrastructure.validation.witness.registry import (
    Severity,
    Stage,
    Tier,
    WitnessVerdict,
)
from spectramr.models.constants import DEFAULT_DIFFUSION_TIMESTEPS

_CATEGORY = "schedule_certification"
_DEFAULT_MATRIX = (256, 256)

#: One audit-twin ``KSpaceUndersamplingProcess`` per distinct construction, shared by
#: the witnesses and health checks that ask for one, so its accelerator is built (and
#: logs ``Creating Accelerator``) once. Keyed on the resolved kwargs; bounded because a
#: corpus sweep audits many configs. A training process fills it during the health
#: check and the bootstrap witnesses, then empties it (:func:`release_process_memo`).
_PROCESS_MEMO: BoundedLRUCache[tuple[Any, ...], Any] = BoundedLRUCache()


def release_process_memo() -> None:
    """Drop every memoised twin; the training process calls it once the bootstrap witnesses ran."""
    _PROCESS_MEMO.clear()


# ---------------------------------------------------------------------------
# config parsing — shared with scripts/ci/check_acceleration_ladder_realisable.py (the horizon is imported from here)
# ---------------------------------------------------------------------------
#: ``cold_diffusion`` is the Gaussian-noise ``ColdDiffusionGenerator``: its forward process is
#: ``q_sample`` and it builds no mask cascade, so the ladder witnesses have nothing to certify.
_NO_MASK_LADDER = frozenset({"cold_diffusion"})


def _is_cold_diffusion(doc: dict) -> bool:
    model = doc.get("model") or {}
    kwargs = model.get("model_kwargs") or {}
    model_type = str(model.get("model_type") or "")
    return ("cold_diffusion" in model_type and model_type not in _NO_MASK_LADDER) or (
        "cold_diffusion" in str(kwargs.get("process_type") or "")
    )


def _degrades_by_mask(doc: dict) -> bool:
    """False when ``training.diffusion.degradation`` names a forward process with no mask ladder."""
    diffusion = (doc.get("training") or {}).get("diffusion")
    return not (isinstance(diffusion, dict) and diffusion.get("degradation") == "rician")


def _undersampling(doc: dict) -> dict:
    return doc.get("undersampling") or doc.get("acceleration") or {}


def phase_encode_axis_of(doc: dict) -> int | None:
    """``data.acquisition.phase_encode_axis``, validated by its schema, or None if undeclared."""
    from spectramr.config.schemas.data_acquisition import DataAcquisitionSchema

    block = (doc.get("data") or {}).get("acquisition")
    return None if block is None else DataAcquisitionSchema(**block).phase_encode_axis


def _matrix(doc: dict) -> tuple[int, int]:
    data = doc.get("data") or {}
    sampling = data.get("sampling") or {}
    patch = sampling.get("patch_size") or data.get("patch_size") or list(_DEFAULT_MATRIX)
    try:
        return int(patch[0]), int(patch[1])
    except (TypeError, ValueError, IndexError):
        return _DEFAULT_MATRIX


def _timesteps(doc: dict) -> int:
    """The horizon the generator is built with, resolved in the builder's order.

    ``training.diffusion.timesteps`` is injected whenever that block exists (the schema
    defaults it), so the ``model_kwargs`` copy only counts on an arm without the block (#2468).
    """
    diffusion = (doc.get("training") or {}).get("diffusion")
    if isinstance(diffusion, dict):
        declared = diffusion.get("timesteps", DEFAULT_DIFFUSION_TIMESTEPS)
        if declared is not None:
            return int(declared)
    declared = ((doc.get("model") or {}).get("model_kwargs") or {}).get("timesteps")
    return DEFAULT_DIFFUSION_TIMESTEPS if declared is None else int(declared)


def subject_settings(subject: Any) -> Any | None:
    """The resolved ``TrainingSettings`` when the surface holds them (audit), else None (CI)."""
    from spectramr.infrastructure.validation.witness.registry import Subject

    return subject.get(Subject.SETTINGS) if subject.provides(frozenset({Subject.SETTINGS})) else None


def build_process_from_config(doc: dict, settings: Any | None = None) -> Any | None:
    """The audit twin of the forward process this config builds, or None.

    Resolved through ``forward_process_registry`` by ``process.type``, with
    ``AccelerationConfigSchema`` + ``resolve_undersampling_kwargs`` and the process's params
    exactly like the runtime generator and the ladder CI gate (issue #550:
    reading raw YAML makes the audit blind to keys the schema drops). Returns
    ``None`` when the config is not a cold-diffusion arm, or when its forward
    process is not a mask cascade (a Rician arm has no ladder to certify).

    ``settings`` is the live config on the audit surface, whose ``doc`` is a full
    ``model_dump``: rebuilding the schema from a dump marks every default as
    declared (an undeclared ``density_power`` reads 2.0 where the runtime builds
    1.6), so the block is taken from ``settings`` and ``model_kwargs`` is the
    overrides, as the generator does.
    """
    if not _is_cold_diffusion(doc) or not _degrades_by_mask(doc):
        return None
    from spectramr.config.schemas.acceleration import AccelerationConfigSchema
    from spectramr.config.schemas.child_node import child_params, child_type
    from spectramr.models.diffusion.forward_process_registry import (
        DEFAULT_PROCESS_TYPE,
        build_forward_process,
        off_grid_forced_kwargs,
        process_params_model,
    )
    from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

    if settings is not None:
        acquisition = settings.data.acquisition
        model_kwargs = dict(settings.model.model_kwargs or {})
        resolved = resolve_undersampling_kwargs(
            settings.undersampling,
            model_kwargs,
            phase_encode_axis=None if acquisition is None else acquisition.phase_encode_axis,
        )
        log_scaled = bool(getattr(settings.data.processing, "enable_log_scaling", False))
    else:
        model_kwargs = dict((doc.get("model") or {}).get("model_kwargs") or {})
        resolved = resolve_undersampling_kwargs(
            AccelerationConfigSchema(**_undersampling(doc)),
            dict(model_kwargs),
            phase_encode_axis=phase_encode_axis_of(doc),
        )
        processing = (doc.get("data") or {}).get("processing") or {}
        log_scaled = bool(processing.get("enable_log_scaling", False))
    # The arm's own process: an off-grid arm certified on a Cartesian ladder certifies nothing.
    process_type = child_type(model_kwargs, "process", DEFAULT_PROCESS_TYPE)
    declared = process_params_model(process_type).model_validate(child_params(model_kwargs, "process"))
    resolved.update(declared.model_dump(exclude_unset=True))
    resolved.update(off_grid_forced_kwargs(process_type, model_kwargs, kspace_log_scaled=log_scaled))
    timesteps = _timesteps(doc)

    # Shared rather than rebuilt. The witnesses only read the process -- the two
    # that touch ``enforce_nested`` restore it in a ``finally`` -- so one
    # instance answers all three, and the accelerator is constructed once.
    key = (process_type, timesteps, tuple(sorted((k, repr(v)) for k, v in resolved.items())))
    cached = _PROCESS_MEMO.get(key)
    if cached is not None:
        return cached

    # Through the run's registry, as the process the run itself builds.
    process = build_forward_process(process_type, num_timesteps=timesteps, **resolved)
    _PROCESS_MEMO[key] = process
    return process


def synthetic_spectral_prior(image_shape: tuple[int, int]) -> torch.Tensor:
    """Deterministic complex k-space batch with a ``1/(1+|k|^2)`` energy law.

    Stand-in for a clean data batch on surfaces with no data access. Centred
    (DC at the matrix centre, matching ``fft2c``'s shifted convention), unit
    peak, zero phase — the allocation audit only reads ``|k|^2``.
    """
    h, w = image_shape
    ky = torch.arange(h, dtype=torch.float32) - h // 2
    kx = torch.arange(w, dtype=torch.float32) - w // 2
    r2 = ky[:, None] ** 2 + kx[None, :] ** 2
    mag = 1.0 / (1.0 + r2)
    return mag.sqrt().to(torch.complex64).view(1, 1, h, w)


def _not_applicable(name: str, tier: Tier, severity: Severity = Severity.INFO) -> WitnessVerdict:
    """A witness that does not apply reports a skip, never a warning.

    The default used to be WARNING, so every non-cold arm failed ``--strict``
    on two schedule witnesses that had nothing to say about it (three ``vf``
    SR arms on 2026-09-02). Non-negotiable 4 makes a warning a failure; a
    not-applicable check is therefore INFO and ``passed=True``.
    """
    return WitnessVerdict(
        witness_name=name,
        passed=True,
        message="not a k-space cold-diffusion arm; schedule certification does not apply",
        severity=severity,
        category=_CATEGORY,
        stage=Stage.CONSTRUCT,
        tier=tier,
    )


def _declared_certification_levels(doc: dict, *needed: str) -> list[dict]:
    """Offline C2/C3 levels of ``undersampling.certification`` that declare every ``needed`` estimate.

    The reach ``tau_hat``, per-level increment ``delta_hat``, and tangential
    defect ``theta_hat`` are estimator-dependent (they need embeddings of the
    admissible sets, ``core/metrics/manifold_diagnostics.py``) and therefore
    CANNOT be computed on the config surface. A config may *declare* measured
    values instead::

        undersampling:
          certification:
            per_level:
              - {t: 1, delta_hat: 0.9, tau_hat: 2.4, theta_hat: 0.31}

    ``resolve_undersampling_kwargs`` does not read the block, so it never
    perturbs the built process. delta_hat and tau_hat must come from the SAME
    estimation law — pairing a synthetic-prior delta with a real-data reach
    produces a ratio that is not ``kappa_t``.
    """
    certification = _undersampling(doc).get("certification") or {}
    levels = certification.get("per_level") or []
    # A config dump carries an undeclared estimate as None.
    return [lv for lv in levels if all(lv.get(name) is not None for name in needed)]


# ---------------------------------------------------------------------------
# witnesses


__all__ = [
    "build_process_from_config",
    "phase_encode_axis_of",
    "subject_settings",
    "synthetic_spectral_prior",
]
