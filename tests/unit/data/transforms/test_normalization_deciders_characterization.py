"""What every normalization decider concludes today, recorded before the deciders were consolidated.

The golden holds, per config of the grid, the train and val chain's k-space and image
normalization (or the error class), the k-space spec the inference strategies resolve,
and whether the chain's k-space spec equals it. Regenerate only for a deliberate,
reported behaviour change: ``SPECTRAMR_REGEN_NORM_GOLDEN=1``.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
from pathlib import Path

import pytest
import torch

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec
from spectramr.data.plane.project.normalization import (
    ImageNormalizationTransform,
    KSpaceNormalizationTransform,
)

GOLDEN = Path(__file__).with_name("_normalization_deciders_golden.jsonl")

_IMAGE_GRID = itertools.product(
    ("m4raw", "kspace", "nifti_paired", "contrast_aware_paired", "nifti", "npy_slice"),
    ("none", "rss_image", "flatten"),
    (False, True),
    ("none", "standard", "minmax", "percentile", "robust_percentile"),
    ("", "enable_image_normalization", "enable_image_rescale"),
)
_KSPACE_GRID = itertools.product(
    ("kspace", "image", "acs", "acs_window"), (False, True), ("target", "input"), (0.95, 0.99)
)


def _grid() -> list[dict]:
    rows = []
    for ds, coil, kn, nt, legacy in _IMAGE_GRID:
        proc = {"enable_kspace_normalization": kn, "normalization_type": nt}
        if legacy:
            proc[legacy] = True
        rows.append({"dataset_type": ds, "coil": coil, "processing": proc})
    for domain, log, ref, pct in _KSPACE_GRID:
        proc = {
            "enable_kspace_normalization": True,
            "kspace_scale_domain": domain,
            "enable_log_scaling": log,
            "kspace_scale_reference": ref,
            "kspace_percentile": pct,
        }
        rows.append({"dataset_type": "m4raw", "coil": "none", "processing": proc})
    return rows


def _walk(transform):
    for child in getattr(transform, "transforms", None) or []:
        yield child
        yield from _walk(child)


def _chain_verdict(cfg, role: str, infer_spec: KSpaceNormalizationSpec) -> dict:
    try:
        chain = build_transform_chain(cfg, role)
    except Exception as exc:  # the verdict IS the exception class
        return {"error": type(exc).__name__}
    ks = [t for t in _walk(chain) if isinstance(t, KSpaceNormalizationTransform)]
    im = [t for t in _walk(chain) if isinstance(t, ImageNormalizationTransform)]
    names = [type(t).__name__ for t in _walk(chain)]
    k_before_mask = None
    if ks:
        after = names[names.index("KSpaceNormalizationTransform") + 1 :]
        k_before_mask = bool(after)
    rescale = [
        [t.out_min, t.out_max, *t.percentiles]
        for t in _walk(chain)
        if type(t).__name__ == "RescaleIntensity"
    ]
    verdict = {
        "kspace": len(ks),
        "kspace_equals_infer_spec": all(t.spec == infer_spec for t in ks),
        "kspace_followed_by_a_step": k_before_mask,
        "image": [
            [
                t.spec.config.strategy.value,
                t.spec.source,
                list(t.spec.config.out_range),
                t.spec.config.percentile,
                t.spec.config.clamp,
                t.spec.config.min_scale,
            ]
            for t in im
        ],
    }
    if rescale:  # minmax is the plane's RescaleIntensity (chain.image_stage), not the project stage
        verdict["rescale"] = rescale
    return verdict


def _record(row: dict) -> dict:
    kwargs = {"dataset_type": row["dataset_type"], "processing": dict(row["processing"])}
    kwargs["coils"] = {"processing_mode": row["coil"]}
    kwargs["acquisition"] = {"phase_encode_axis": -1, "acquired_pe_lines": 32}
    if row["dataset_type"] == "contrast_aware_paired":
        kwargs["input_contrast"] = {"name": "ULF"}
        kwargs["target_contrast"] = {"name": "HF"}
    out = {"config": row}
    try:
        data = DataConfigSchema(**kwargs)
    except Exception as exc:
        out["schema_error"] = type(exc).__name__
        return out
    infer_spec = KSpaceNormalizationSpec.from_data_config(data)
    out["infer_spec"] = dataclasses.asdict(infer_spec)
    try:
        cfg = chain_config_from_settings(data)
    except Exception as exc:
        out["chain_config_error"] = type(exc).__name__
        return out
    out["train"] = _chain_verdict(cfg, "train", infer_spec)
    out["val"] = _chain_verdict(cfg, "val", infer_spec)
    return out


def _golden() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.read_text().splitlines()]


def _measure() -> list[dict]:
    return json.loads(json.dumps([_record(r) for r in _grid()]))




def test_train_and_val_chains_decide_alike_on_every_config() -> None:
    for rec in _golden():
        if "train" in rec:
            assert rec["train"] == rec["val"], rec["config"]


def test_the_chain_and_the_inference_strategies_resolve_one_kspace_spec() -> None:
    for rec in _golden():
        for role in ("train", "val"):
            verdict = rec.get(role, {})
            if verdict.get("kspace"):
                assert verdict["kspace_equals_infer_spec"], rec["config"]
                assert verdict["kspace_followed_by_a_step"], rec["config"]


def test_owner_flags_of_the_inference_strategies() -> None:
    from spectramr.infrastructure.inference.base_inference_strategy import BaseInferenceStrategy
    from spectramr.infrastructure.inference.cold_diffusion_inference_strategy import (
        ColdDiffusionInferenceStrategy,
    )
    from spectramr.infrastructure.inference.diffusion_inference_strategy import (
        DiffusionInferenceStrategy,
    )

    assert BaseInferenceStrategy.owns_kspace_normalization is False
    assert ColdDiffusionInferenceStrategy.owns_kspace_normalization is True
    assert DiffusionInferenceStrategy.owns_kspace_normalization is True


def _phantom_kspace(size: int = 64, coils: int = 4) -> torch.Tensor:
    from spectramr.infrastructure.physics.fft_ops import fft2c

    yy, xx = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
    gen = torch.Generator().manual_seed(0)
    img = ((xx**2 + yy**2) < 0.6).float() * (1 + 0.3 * xx)
    img = img + 0.01 * torch.randn(size, size, generator=gen)
    stack = torch.stack([img * (1 + 0.2 * c * yy) for c in range(coils)]).to(torch.complex64)
    k = fft2c(stack) * 1e3
    return torch.view_as_real(k).permute(0, 3, 1, 2).reshape(2 * coils, size, size)[None]


@pytest.mark.parametrize("domain", ["kspace", "image", "acs", "acs_window"])
@pytest.mark.parametrize("log", [False, True])
def test_infer_round_trip_is_the_identity_only_without_log_scaling(domain, log) -> None:
    """O7-2 evidence: chain normalize -> director denormalize -> strategy normalize."""
    spec = KSpaceNormalizationSpec(
        enabled=True,
        log_scaling=log,
        scale_domain=domain,
        center_fraction=0.25,
        phase_encode_axis=-1,
    )
    x = _phantom_kspace()
    y, scale = spec.normalize(x, channel_dim=1, reference="target")
    raw = spec.denormalize(y, scale, channel_dim=1)
    again, _ = spec.normalize(raw, scale=scale, channel_dim=1, reference="input")
    if not log:
        assert torch.equal(again, y)
    else:
        assert not torch.equal(again, y)
        assert (again - y).abs().max() <= 4 * torch.finfo(torch.float32).eps * y.abs().max()
