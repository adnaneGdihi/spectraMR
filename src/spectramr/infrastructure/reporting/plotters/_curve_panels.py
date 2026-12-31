r"""Default panel set for the learning-curves figure.

A learning-curve figure answers three questions -- is it converging, is it
generalising, and is it better than doing nothing -- so the default is one panel
per quantity with train and validation *on the same axes*:

* ``loss``: the training total (one column; ``loss`` and ``g_total_loss`` are the
  same series under two names on most strategies) against the validation loss.
* ``psnr`` / ``ssim``: training against validation, plus the zero-filled
  identity score (``val_zf_*``) as a reference line -- a model under that line has
  learned nothing the input did not already hold.

Picking "every metric whose name contains loss" instead gave six panels, two of
them the same series and three empty (``best``/``final`` scalars have no step).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from spectramr.infrastructure.reporting.metric_names import annotate_frame

#: Training-total column names, in preference order.
TRAIN_TOTALS: tuple[str, ...] = ("loss", "total_loss", "g_total_loss", "generator_loss")
_PSNR = ("psnr", "robust_mri_psnr")
_SSIM = ("ssim", "clinical_ssim")


@dataclass(frozen=True)
class Panel:
    """One axes: a quantity, its train/val rows and an optional identity row."""

    title: str
    train: pd.DataFrame
    val: pd.DataFrame
    identity: pd.DataFrame


def rolling_median(values: pd.Series) -> pd.Series:
    """Centred rolling median over about 5 % of the points (25 at most).

    A series short enough to read point by point is returned as it is. A running average
    seeded with the first loss drew a slow decay that the run never had.
    """
    window = min(len(values) // 20, 12) * 2 + 1
    if window < 3:
        return values
    return values.rolling(window, center=True, min_periods=1).median()


def _stepped(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["step"].fillna(-1) >= 0) & df["value"].notna()]


def _pick(df: pd.DataFrame, split: str, bases: tuple[str, ...]) -> pd.DataFrame:
    """Per method, rows of its first base in ``bases`` in ``split``; plain over ``_mean``.

    Chosen per method: arms that log ``loss`` beside arms that log
    ``g_total_loss``, or ``val_psnr`` beside a cascade's ``val_psnr_mean``,
    must all reach the panel.
    """
    rows = df[(df["split"] == split) & df["headline"].astype(bool)]
    picked = []
    for _, own in rows.groupby("method", sort=False):
        for base in bases:
            hit = own[own["base_metric"] == base]
            if hit.empty:
                continue
            plain = hit[~hit["metric"].astype(str).str.endswith("_mean")]
            picked.append(plain if not plain.empty else hit)
            break
    return pd.concat(picked) if picked else rows.iloc[0:0]


def _most_logged(df: pd.DataFrame, bases: tuple[str, ...]) -> str:
    """The base metric most methods logged; earlier in ``bases`` wins a tie."""
    return max(bases, key=lambda b: df.loc[df["base_metric"] == b, "method"].nunique())


def default_panels(df: pd.DataFrame) -> list[Panel]:
    """The panels the run has data for, in loss / PSNR / SSIM order."""
    if df is None or df.empty or not {"metric", "split", "step", "value"} <= set(df.columns):
        return []
    if "base_metric" not in df.columns:
        df = annotate_frame(df)
    df = _stepped(df)
    if df.empty:
        return []
    panels = []
    for family, bases in (("loss", TRAIN_TOTALS), ("psnr", _PSNR), ("ssim", _SSIM)):
        # one metric per panel: two arms' differently scaled PSNRs never share an axis
        title = family if family == "loss" else _most_logged(df, bases)
        bases = bases if family == "loss" else (title,)
        val_bases = ("loss",) if title == "loss" else bases
        train, val = _pick(df, "train", bases), _pick(df, "val", val_bases)
        identity = _pick(df, "val", (f"zf_{title}",)) if title != "loss" else df.iloc[0:0]
        if not train.empty or not val.empty:
            panels.append(Panel(title, train, val, identity))
    return panels


__all__ = ["TRAIN_TOTALS", "Panel", "default_panels", "rolling_median"]
