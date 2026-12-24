"""Tiny ``TrainingSettings`` built from real k-space cohort arms, for CPU build tests.

Each arm is loaded as written, with only its model width/depth knobs shrunk, so the build
goes through the production kwarg resolution and ``ModelBuilder.build_generator``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from spectramr.config.settings import TrainingSettings

REPO = Path(__file__).resolve().parents[2]
_KS = REPO / "experiments" / "inprogress" / "kspace_filling"

#: Backbones that build no contrast embedding; data.multi_contrast would size one (Article 8.3).
_NO_CONTRAST_EMBEDDING = frozenset({"swin_diff_rec_kan", "diff_varnet_kan"})

#: backbone -> (arm, model_kwargs overrides that make it tiny; ``backbone_params`` merge into the node)
TINY_ARMS: dict[str, tuple[Path, dict[str, Any]]] = {
    "complex_unet": (
        _KS / "attention_shootout" / "experiment_11_attention_none.yaml",
        {"base_channels": 8, "num_res_blocks": 1, "time_embedding_dim": 32},
    ),
    "dit": (
        _KS / "plateau_screen" / "experiment_11_screen_dit_all.yaml",
        {
            "base_channels": 32,
            "backbone_params": {"num_layers": 1, "num_heads": 2},
            "time_embedding_dim": 32,
        },
    ),
    "diffit": (
        _KS / "sota_backbones" / "experiment_11_sota_diffit.yaml",
        {
            "base_channels": 32,
            "backbone_params": {"num_layers": 1, "num_heads": 2},
            "time_embedding_dim": 32,
        },
    ),
    "uvit": (
        _KS / "sota_backbones" / "experiment_11_sota_uvit.yaml",
        {
            "base_channels": 32,
            "backbone_params": {"num_layers": 3, "num_heads": 2},
            "time_embedding_dim": 32,
        },
    ),
    "hat": (
        _KS / "sota_backbones" / "experiment_11_sota_hat.yaml",
        {
            "base_channels": 16,
            "backbone_params": {"num_layers": 1, "num_heads": 2},
            "time_embedding_dim": 32,
        },
    ),
    "kspace_former": (
        _KS / "sota_backbones" / "experiment_11_sota_kspace_former.yaml",
        {
            "base_channels": 32,
            "backbone_params": {"num_layers": 1, "num_heads": 2, "stem_channels": 8},
            "time_embedding_dim": 32,
        },
    ),
    "kspace_ar": (
        _KS / "sota_backbones" / "experiment_11_sota_kspace_ar.yaml",
        {
            "base_channels": 32,
            "backbone_params": {"num_layers": 1, "num_heads": 2},
            "time_embedding_dim": 32,
        },
    ),
    "kspace_masked": (
        _KS / "sota_backbones" / "experiment_11_sota_kspace_masked.yaml",
        {
            "base_channels": 32,
            "backbone_params": {"num_layers": 1, "num_heads": 2},
            "time_embedding_dim": 32,
        },
    ),
    "nafnet": (
        _KS / "experiment_11e_nafnet.yaml",
        {"base_channels": 8, "num_res_blocks": 1, "time_embedding_dim": 32},
    ),
    "swin_diff_rec": (
        _KS / "experiment_11a_swin_diff_rec.yaml",
        {"base_channels": 16, "num_res_blocks": 1, "time_embedding_dim": 32},
    ),
    "diff_varnet": (
        _KS / "experiment_11b_diff_varnet.yaml",
        {"base_channels": 8, "num_res_blocks": 1, "time_embedding_dim": 32},
    ),
    # No arm declares the KAN variants; they are the plain arms with the backbone swapped.
    "swin_diff_rec_kan": (
        _KS / "experiment_11a_swin_diff_rec.yaml",
        {
            "backbone": {"type": "swin_diff_rec_kan"},
            "base_channels": 16,
            "num_res_blocks": 1,
            "time_embedding_dim": 32,
        },
    ),
    "diff_varnet_kan": (
        _KS / "experiment_11b_diff_varnet.yaml",
        {
            "backbone": {"type": "diff_varnet_kan", "params": {}},
            "base_channels": 8,
            "num_res_blocks": 1,
            "time_embedding_dim": 32,
        },
    ),
    "e2e_varnet": (
        _KS / "baselines_regular" / "baseline_e2e_varnet_sme.yaml",
        {
            "time_embedding_dim": 32,
            "backbone": {
                "type": "e2e_varnet",
                "params": {
                    "num_cascades": 1,
                    "base_channels": 4,
                    "depth": 2,
                    "sens_maps": "estimated",
                    "sens_base_channels": 2,
                    "sens_depth": 2,
                },
            },
        },
    ),
    "modl": (
        _KS / "baselines_regular" / "baseline_modl.yaml",
        {
            "time_embedding_dim": 32,
            "backbone": {
                "type": "modl",
                "params": {
                    "num_cascades": 1,
                    "num_cg_iterations": 1,
                    "base_channels": 4,
                    "num_layers": 3,
                    "lambda_init": 0.05,
                },
            },
        },
    ),
    "score_mri": (
        _KS / "baselines_regular" / "baseline_score_mri.yaml",
        {
            "base_channels": 8,
            "time_embedding_dim": 32,
            "backbone": {
                "type": "score_mri",
                "params": {
                    "sigma_min": 0.01,
                    "sigma_max": 200.0,
                    "num_steps": 2000,
                    "snr": 0.16,
                    "corrector_steps": 1,
                    "seed": 42,
                    "channel_mult": [1, 2],
                },
            },
        },
    ),
}


def tiny_settings(
    tmp_dir: Path,
    backbone: str,
    *,
    initialization: dict[str, Any] | None = None,
    model_fields: dict[str, Any] | None = None,
    **model_kwargs: Any,
) -> TrainingSettings:
    """Load ``backbone``'s arm with its width shrunk.

    ``initialization`` sets ``model.initialization``; ``model_fields`` sets other ``model.*``.
    """
    arm, tiny = TINY_ARMS[backbone]
    raw = yaml.safe_load(arm.read_text())
    overrides = {**tiny, **model_kwargs}
    # Backbone knobs live in the backbone node's params, beside the arm's own.
    node_params = overrides.pop("backbone_params", None)
    raw["model"]["model_kwargs"].update(overrides)
    if node_params:
        node = raw["model"]["model_kwargs"]["backbone"]
        node["params"] = {**(node.get("params") or {}), **node_params}
    if backbone in _NO_CONTRAST_EMBEDDING:
        raw["data"]["multi_contrast"]["enabled"] = False
    raw["model"].update(model_fields or {})
    if initialization is not None:
        raw["model"]["initialization"] = initialization
    path = tmp_dir / f"{backbone}_{len(list(tmp_dir.iterdir()))}.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return TrainingSettings.from_yaml(str(path))
