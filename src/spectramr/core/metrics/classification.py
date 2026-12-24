"""Classification Metrics Module.

Implements standard classification evaluation metrics such as
accuracy, precision, recall, and F1-score across various averaging strategies.
"""

import importlib.util
from types import ModuleType

import torch

# Presence only: importing sklearn.metrics (+ pandas, ~1 s) is deferred to first use,
# because the metric-registry walk imports this module on every launch.
SKLEARN_AVAILABLE = importlib.util.find_spec("sklearn") is not None


def _require_sklearn() -> ModuleType:
    """Return ``sklearn.metrics``, raising a clear error when scikit-learn is unusable.

    scikit-learn is a REQUIRED dependency in pyproject; this guard only
    fires in a degraded cluster env. Raising at use-time (not import-time)
    keeps the module importable so walk-discovery still fires the rest of
    the metric registrations.
    """
    message = "This classification metric requires scikit-learn (pip install scikit-learn)."
    if not SKLEARN_AVAILABLE:
        raise ImportError(message)
    try:
        return importlib.import_module("sklearn.metrics")
    except ImportError as exc:
        raise ImportError(f"{message} Import failed: {exc!r}") from exc


class ClassificationEvaluator:
    """Evaluator for classification tasks.

    Computes accuracy, precision, recall, and F1 scores.

    .. math::

        Accuracy = \\frac{TP + TN}{TP + TN + FP + FN}

        Precision = \\frac{TP}{TP + FP}

        Recall = \\frac{TP}{TP + FN}

        F1 = 2 \\cdot \\frac{Precision \\cdot Recall}{Precision + Recall}
    """

    def __init__(self, num_classes: int = 2, average: str = "macro"):
        self.num_classes = num_classes
        valid_averages = ["micro", "macro", "weighted", "binary"]
        # No-silent-fallback (CLAUDE.md #9): an unknown averaging strategy must
        # raise rather than silently degrade to 'macro' (which would report a
        # different, plausible-looking score for a typo'd config).
        if average not in valid_averages:
            raise ValueError(f"Unknown average {average!r}; expected one of {valid_averages}.")
        self.average = average

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
        """Evaluate classification predictions.

        Args:
            pred: Predicted logits [B, C] or class indices [B]
            target: Ground truth labels [B]

        Returns:
            Dictionary of evaluation metrics

        """
        skm = _require_sklearn()

        # Convert logits to predictions if needed
        if pred.dim() == 2:
            pred = torch.argmax(pred, dim=1)

        # Convert to numpy
        pred_np = pred.cpu().numpy()
        target_np = target.cpu().numpy()

        results = {}

        # Basic metrics
        results["accuracy"] = skm.accuracy_score(target_np, pred_np)

        if self.num_classes > 2:
            results["precision"] = skm.precision_score(
                target_np,
                pred_np,
                average=self.average,
                zero_division=0,
            )
            results["recall"] = skm.recall_score(
                target_np,
                pred_np,
                average=self.average,
                zero_division=0,
            )
            results["f1"] = skm.f1_score(
                target_np,
                pred_np,
                average=self.average,
                zero_division=0,
            )
        else:
            results["precision"] = skm.precision_score(target_np, pred_np, zero_division=0)
            results["recall"] = skm.recall_score(target_np, pred_np, zero_division=0)
            results["f1"] = skm.f1_score(target_np, pred_np, zero_division=0)

        return results
