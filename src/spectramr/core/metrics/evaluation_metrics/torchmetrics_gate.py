"""One place that probes torchmetrics and owns its availability flag and import error."""

from typing import NoReturn

from spectramr.core.metrics.evaluation_metrics.base import logger

# Resolved on first use: importing torchmetrics.image drags in matplotlib.pyplot
# and transformers (~3 s), which the model-registry walk must not pay for.
TORCHMETRICS_AVAILABLE: bool | None = None
_TORCHMETRICS_IMPORT_ERROR: ImportError | None = None


def torchmetrics_available() -> bool:
    """Whether torchmetrics imports; probes once, honours an explicit override."""
    global TORCHMETRICS_AVAILABLE, _TORCHMETRICS_IMPORT_ERROR
    if TORCHMETRICS_AVAILABLE is None:
        try:
            import torchmetrics.image  # noqa: F401

            TORCHMETRICS_AVAILABLE = True
        except ImportError as exc:
            TORCHMETRICS_AVAILABLE = False
            _TORCHMETRICS_IMPORT_ERROR = exc
            logger.warning("torchmetrics unavailable: %r", exc)
    return TORCHMETRICS_AVAILABLE


def _require_torchmetrics(metric_name: str) -> NoReturn:
    """Refuse to fabricate a score when torchmetrics cannot be imported.

    The old fallback returned ``torch.tensor(0.0)`` — a value indistinguishable
    from a real perfect LPIPS / MS-SSIM / UQI / KID score. Several arms set
    ``primary_metric: lpips``; a constant 0.0 makes the plateau monitor register
    one spurious "improvement" and then never again, so early stopping fires at
    ``patience`` and checkpoint selection is arbitrary (pitfalls #9/#10/#18).

    Raise instead. In the ``ValidationMetricsComputer`` loop this is caught and
    recorded as ``NaN`` ("not computed") with a warning naming the root cause —
    honest, not fabricated; a direct call (test/script) gets a hard failure.

    NOTE: ``torchmetrics`` is genuinely undeclared in ``pyproject.toml`` and its
    import can also fail on a version conflict (it requires ``huggingface-hub
    <1.0``); either way this fires. See ``docs/review_fixes_2026_07_01.rst``.
    """
    torchmetrics_available()
    raise RuntimeError(
        f"Metric {metric_name!r} requires torchmetrics, which is unavailable "
        f"(TORCHMETRICS_AVAILABLE=False; root cause: {_TORCHMETRICS_IMPORT_ERROR!r}). "
        f"Refusing to report a fabricated 0.0. Fix the environment so torchmetrics "
        f"imports cleanly (it needs huggingface-hub<1.0) via `pip install -e '.[dev]'`, "
        f"or remove {metric_name!r} from validation.scoring.compute."
    )


def torchmetrics_import_error() -> ImportError | None:
    """The error that made torchmetrics unavailable, or ``None`` while it is not known to be."""
    return _TORCHMETRICS_IMPORT_ERROR
