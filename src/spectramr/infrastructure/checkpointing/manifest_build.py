"""Builds the provenance record ``meta["manifest"]`` once per run and stamps the loader's split into it.

The schema, the closed sections and the refusals live in ``manifest``. Like it, no ``from __future__
import annotations`` here: on 3.12 it breaks ``NotRequired``.
"""

import platform
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from spectramr.core.native_extension import extension_version
from spectramr.infrastructure.checkpointing.manifest import (
    DECLARED_NONE,
    UNAVAILABLE,
    UNRESOLVED,
    Manifest,
    check_body,
)

if TYPE_CHECKING:
    from spectramr.data.splits.split_provenance import SplitProvenance

__all__ = ["build_manifest", "stamp_data_split"]


def _complex_convention(config: Any) -> str:
    from spectramr.models.registry import get_model_capabilities

    caps = get_model_capabilities(config.model.model_type)
    if caps is None or (
        caps.accepts_complex is None and caps.expects_real_imag_interleaved is None
    ):
        return "unannotated"
    if caps.expects_real_imag_interleaved:
        return "real_imag_channels"
    return "complex64" if caps.accepts_complex else "magnitude"


def _prior_hash(config: Any) -> str:
    """Hash of the declared theta prior, or ``declared-none`` when the twin declares none."""
    from spectramr.config.schemas.theta_prior import theta_prior_sha256
    from spectramr.infrastructure.physics.digital_twin.theta_prior import require_valid_prior

    dt = getattr(getattr(config, "physics", None), "digital_twin", None)
    # The hash checks the config alone; the severity laws are refused here, before it is stamped.
    require_valid_prior(dt)
    digest = theta_prior_sha256(dt)
    return DECLARED_NONE if digest is None else digest


def build_manifest(config: Any) -> Manifest:
    """Build the record once per run (rule 26), where the loop computes its fingerprint.

    ``config`` is the frozen ``TrainingSettings``. Reads the run identity the bootstrap
    already published (one ``git`` probe per run, not per save). Host-side, once per run.
    Raises when the config does not dump: ``config_fingerprint`` fails open to None.
    """
    from spectramr import __version__
    from spectramr.core.seeding import run_seed
    from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec
    from spectramr.infrastructure.logging.provenance import config_fingerprint, torch_runtime
    from spectramr.infrastructure.training.snapshot_provenance import run_identity

    fingerprint = config_fingerprint(config)
    if fingerprint is None:
        raise ValueError(
            "manifest.run.config_fingerprint is None: the resolved config did not dump "
            "(config_fingerprint fails open); refusing to stamp a checkpoint without it"
        )
    ident = run_identity()
    torch_info = torch_runtime()
    manifest: Manifest = {
        "run": {
            "config_fingerprint": fingerprint,
            "git_sha": ident.get("git_sha") or UNAVAILABLE,
            "git_dirty": bool(ident.get("git_dirty")),
            "seed": run_seed(),
            "run_id": str(ident["run_id"]),
            "library_versions": {
                "spectramr": __version__,
                "spectramr_io": extension_version() or UNAVAILABLE,
                "torch": str(torch_info.get("version", UNAVAILABLE)),
                "python": platform.python_version(),
                "cuda_compiled": str(torch_info.get("cuda_compiled") or "none"),
            },
        },
        "data": {
            # The split fields are replaced by ``stamp_data_split`` once the loader has run.
            "split_hashes": {"*": DECLARED_NONE},
            "split_identity": DECLARED_NONE,
            "prior_hash": _prior_hash(config),
            "normalization": asdict(KSpaceNormalizationSpec.from_data_config(config.data)),
            "complex_convention": _complex_convention(config),
        },
        "lifecycle": {"stage": UNRESOLVED, "parents": [], "history": []},
    }
    check_body(manifest, refuse_unknown=False)
    return manifest


def stamp_data_split(
    manifest: Manifest | None, data_split: "SplitProvenance | None"
) -> Manifest | None:
    """``manifest`` carrying the loader's split guard stamps (``SplitProvenance.split_hashes``).

    A run whose pipeline recorded none keeps ``declared-none``. Host-side, once per run.
    """
    hashes = data_split.split_hashes if data_split is not None else None
    if manifest is None or not hashes:
        return manifest
    from spectramr.data.splits.split_guard import SOURCE_RANK

    weakest = max((e["identity_source"] for e in hashes.values()), key=SOURCE_RANK.__getitem__)
    data = {
        **manifest["data"],
        "split_hashes": {role: e["records_sha256"] for role, e in hashes.items()},
        "split_identity": weakest,
    }
    return {**manifest, "data": data}  # type: ignore[typeddict-item]
