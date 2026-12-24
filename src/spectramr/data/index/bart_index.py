"""BART arrays as loader records: the basenames under a root and each record's header-only recon
``(H, W)``, read from the ``.hdr`` alone so the patch-compat filter needs no reconstruction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from spectramr.config.schemas.data import BartConfigSchema
from spectramr.data.io_strategies import BartCflStrategy

__all__ = ["bart_index_record", "build_bart_index", "recon_hw_header_only"]


def build_bart_index(data_root: str | Path, file_pattern: str | None = None) -> list[str]:
    """List BART array basenames under ``data_root`` (excludes ``*_traj.cfl``).

    ``file_pattern`` (e.g. ``'b1map'``) restricts to basenames containing it, so a
    mixed directory loads only the matching arrays. Returns the suffix-stripped
    basenames (BART addresses arrays by basename), sorted for determinism. Raises
    if ``data_root`` does not exist.
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"BART data_root does not exist: {root}")
    cfls = sorted(
        p
        for p in root.rglob("*.cfl")
        if not p.stem.endswith("_traj") and (file_pattern is None or file_pattern in p.stem)
    )
    return [str(p.with_suffix("")) for p in cfls]


def recon_hw_header_only(
    base: str, bart_dim_map: dict[str, int], sampling: str
) -> tuple[int, int] | None:
    """Recon image ``(H, W)`` from the BART ``.hdr`` header ALONE.

    No ``.cfl`` payload read, no NUFFT. Mirrors the recon geometry used by
    :meth:`_cartesian_recon` / :meth:`_noncartesian_recon`: a Cartesian
    recon is ``(readout, phase)``; a radial NUFFT recon is the
    ~2x-oversampled square ``(readout // 2)²``. This lets the queue-build
    filter drop volumes smaller than ``patch_size`` without reconstructing
    them (the F5 fix for the radial queue-build OOM). Returns ``None`` if the
    header is missing/malformed or lacks the ``readout`` role.
    """
    try:
        p = Path(base)
        hdr = (p.with_suffix("") if p.suffix == ".cfl" else p).with_suffix(".hdr")
        dims = BartCflStrategy._parse_dims(hdr.read_text())
        ro = int(dims[bart_dim_map["readout"]])
        if sampling == "cartesian":
            return (ro, int(dims[bart_dim_map["phase"]]))
        return (max(ro // 2, 1), max(ro // 2, 1))
    except (OSError, KeyError, IndexError, ValueError):
        return None


def bart_index_record(item: str | dict[str, Any], cfg: BartConfigSchema) -> dict[str, Any]:
    """Normalise an index entry to ``{"path", "file_id", ["shape"]}``.

    Accepts the flat string indices both :func:`build_bart_index` and
    :func:`build_index_from_manifest` return (BART addresses arrays by
    basename), plus a pre-built dict for forward-compat. Attaches the recon
    ``shape`` ``[1, H, W]`` when derivable from the header alone (F5).
    """
    rec: dict[str, Any] = dict(item) if isinstance(item, dict) else {"path": item}
    base = rec.get("path")
    if base is not None:
        rec.setdefault("file_id", Path(str(base)).stem)  # the id its samples already carry
    if base is not None and "shape" not in rec:
        hw = recon_hw_header_only(str(base), cfg.bart_dim_map, cfg.sampling)
        if hw is not None:
            rec["shape"] = [1, hw[0], hw[1]]
    return rec
