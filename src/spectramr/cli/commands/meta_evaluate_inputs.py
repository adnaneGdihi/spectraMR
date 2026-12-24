"""Clean-reference volumes for ``spectramr meta-evaluate``."""

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)


def _synthesize_phantom_volumes(n: int, seed: int) -> "list[tuple[str, 'torch.Tensor']]":
    """Build deterministic phantom slices for smoke runs (no real data)."""
    import torch

    volumes: list[tuple[str, torch.Tensor]] = []
    gen = torch.Generator().manual_seed(seed)
    for i in range(n):
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, 64),
            torch.linspace(-1, 1, 64),
            indexing="ij",
        )
        r = torch.sqrt(xx**2 + yy**2)
        phantom = torch.exp(-(r**2) / 0.5) + 0.3 * torch.randn((64, 64), generator=gen).abs()
        volumes.append((f"phantom_{i}", phantom.float().unsqueeze(0)))
    return volumes


def _load_clean_volumes_from_pt(
    input_dir: Path,
    max_subjects: int,
    device: "torch.device | None" = None,
) -> "list[tuple[str, 'torch.Tensor']]":
    """Load `.pt` clean references.

    Delegates to :class:`spectramr.data.sources.meta_eval_clean_refs.MetaEvalCleanRefsDataset`
    so the file → tensor transition lives in the data SSOT subtree
    (CLAUDE.md pitfall #11). Phase 4 of
    ``TODO/backlog_ssot_and_layering_cleanup.md``.
    """
    from spectramr.data.sources.meta_eval_clean_refs import load_clean_volumes

    return load_clean_volumes(input_dir, max_subjects=max_subjects, device=device)


def _load_clean_volumes(
    input_dir: Path,
    max_subjects: int,
    max_contrasts: int = 3,
    contrasts: tuple[str, ...] | None = None,
    device: "torch.device | None" = None,
    assets_out: "dict[str, object] | None" = None,
    dataset_kind: str = "m4raw",
    allow_incomplete: bool = False,
    grid_out: "dict[str, object] | None" = None,
) -> "list[tuple[str, 'torch.Tensor']]":
    """Dispatch by file extension. .pt → direct load; .h5 → pseudo-GT.

    ``assets_out``, when provided, is populated with ``{content_id:
    MetricContext}`` of the real acquisition assets for .h5 (multi-coil)
    inputs — the .pt path carries no coil data, so it stays empty there.

    Raises:
        FileNotFoundError: ``input_dir`` does not exist.
        RuntimeError: directory exists but yields no usable volumes.
    """
    if not input_dir.exists():
        raise FileNotFoundError(
            f"--input directory not found: {input_dir}. "
            "Point at a directory of .pt clean references, a directory of "
            "M4Raw .h5 files (databases/m4raw/data/multicoil_train), or "
            "omit --input for the synthetic-phantom smoke mode."
        )
    pt_files = sorted(input_dir.glob("*.pt"))
    h5_files = sorted(input_dir.glob("*.h5")) or sorted(input_dir.rglob("*.h5"))
    if pt_files:
        volumes = _load_clean_volumes_from_pt(input_dir, max_subjects, device=device)
    elif h5_files:
        from spectramr.data.sources.meta_eval_clean_refs import load_clean_volumes_from_h5

        volumes = load_clean_volumes_from_h5(
            input_dir,
            max_subjects=max_subjects,
            max_contrasts=max_contrasts,
            contrasts=contrasts,
            device=device,
            assets_out=assets_out,
            dataset_kind=dataset_kind,
            allow_incomplete=allow_incomplete,
            grid_out=grid_out,
        )
    else:
        raise RuntimeError(
            f"--input={input_dir} contains no .pt or .h5 files. "
            "Run `scripts/sim2rank/run_meta_eval_all_datasets.py` to materialize "
            "clean refs, or point --input at databases/m4raw/data/multicoil_train."
        )
    if not volumes:
        raise RuntimeError(
            f"--input={input_dir} matched files but produced zero usable "
            f"tensors (checked {len(pt_files)} .pt and {len(h5_files)} .h5). "
            "Refusing to silently fall back to synthetic phantoms — see "
            "CLAUDE.md pitfall #9."
        )
    return volumes
