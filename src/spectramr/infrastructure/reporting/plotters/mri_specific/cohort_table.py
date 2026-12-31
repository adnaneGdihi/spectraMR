r"""Figure A.11 — Cohort descriptor visual + statement.

Rendered as a one-row figure containing a bar of split sizes and a
text panel with summary statistics. The structured *table* form is in
``spectramr.infrastructure.reporting.tables.dataset_descriptor``; this is the
graphical companion.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from spectramr.infrastructure.reporting.legend import sparse_ticks
from spectramr.infrastructure.reporting.metadata import RunMetadata, stamp_figure, write_sidecar
from spectramr.infrastructure.reporting.palette import MUTED, SERIES
from spectramr.infrastructure.reporting.style import column_width, save_figure, use_default_style


def make(
    df: pd.DataFrame,
    out_path: str | Path,
    *,
    cohort: dict | None = None,
    formats: tuple[str, ...] = ("pdf", "png"),
    dpi: int = 600,
    metadata: RunMetadata | None = None,
) -> Path | None:
    """Build the cohort visual.

    Args:
        cohort: dict containing at least ``{train_n, val_n, test_n}``;
            optional ``age_mean``, ``age_std``, ``sex_split``, ``scanners``.
    """
    if not cohort:
        return None
    out_path = Path(out_path)

    use_default_style()
    fig, (ax_bar, ax_txt) = plt.subplots(
        1, 2, figsize=(column_width("onehalf"), 1.5), gridspec_kw={"width_ratios": [1, 1.3]}
    )
    splits = [("training", "train_n"), ("validation", "val_n"), ("test", "test_n")]
    counts = [cohort.get(key, 0) for _, key in splits]
    ax_bar.barh([name for name, _ in splits], counts, height=0.55, color=SERIES)
    ax_bar.invert_yaxis()
    ax_bar.tick_params(axis="y", length=0)
    ax_bar.set_xlabel("subjects")
    sparse_ticks(ax_bar, axes="x")

    age, spread = cohort.get("age_mean"), cohort.get("age_std")
    known = isinstance(age, (int, float))
    facts = [
        ("Subjects", sum(counts)),
        ("Age, years", (f"{age:.1f} ± {spread:.1f}" if isinstance(spread, (int, float))
                        else f"{age:.1f}") if known else None),
        ("Sex", cohort.get("sex_split")),
        ("Scanners", cohort.get("scanners")),
        ("Pathology", cohort.get("pathology")),
        ("Split rule", cohort.get("split_rule", "subject-level (no slice leakage)")),
    ]
    ax_txt.set_axis_off()
    ax_txt.set_ylim(len(facts), 0)
    for i, (name, value) in enumerate(facts):
        ax_txt.text(0, i + 0.5, name, va="center", color=MUTED)
        ax_txt.text(0.32, i + 0.5, "not recorded" if value is None else str(value), va="center")

    fig.tight_layout()
    if metadata is not None:
        stamp_figure(fig, metadata)
    out_path = Path(out_path)
    written = save_figure(fig, out_path.parent, out_path.stem, formats=formats, dpi=dpi)
    primary = written.get(formats[0], out_path)
    if metadata is not None:
        write_sidecar(primary, metadata)
    return primary
