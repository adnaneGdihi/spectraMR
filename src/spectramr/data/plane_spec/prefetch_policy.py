"""The one owner of what ``data.loader.prefetch_factor`` means on each route."""

from __future__ import annotations

from spectramr.config.schemas.data import PREFETCH_AUTO, validate_prefetch_factor

__all__ = ["TORCH_DEFAULT_PREFETCH", "resolve_plain_prefetch", "resolve_subject_prefetch"]


# torch's DataLoader default, and what every queue received before #2673. The
# "auto" resolution never goes below it, so no run gets less prefetch than before.
TORCH_DEFAULT_PREFETCH = 2


def _ceil_div(numerator: int, denominator: int) -> int:
    return -(-numerator // denominator)


def resolve_plain_prefetch(setting: object) -> int:
    """Resolve the plain DataLoader's ``prefetch_factor`` (batches per worker).

    ``"auto"`` is torch's default; the loader builders drop it when there are no workers.

    Raises:
        ValueError: ``setting`` is neither ``"auto"`` nor an int >= 1.
    """
    checked = validate_prefetch_factor(setting)
    return TORCH_DEFAULT_PREFETCH if checked == PREFETCH_AUTO else int(checked)


def resolve_subject_prefetch(
    setting: object,
    *,
    queue_length: int,
    samples_per_volume: int,
    num_workers: int,
) -> int | None:
    """Resolve the subject loader's ``prefetch_factor`` for one queue.

    Args:
        setting: ``data.loader.prefetch_factor``: ``"auto"`` or an explicit int >= 1.
        queue_length: the queue's ``max_length``.
        samples_per_volume: patches drawn per subject.
        num_workers: the subject loader's worker count *after* any topology clamp.

    Returns:
        ``None`` when ``num_workers == 0`` (torch rejects a ``prefetch_factor``
        without workers, and the main process loads subjects synchronously
        anyway); otherwise the per-worker prefetch depth. ``"auto"`` resolves to
        ``ceil(ceil(queue_length / samples_per_volume) / num_workers)``, floored
        at :data:`TORCH_DEFAULT_PREFETCH`, so one refill's subjects are already
        loading while the previous refill's patches train.

    Raises:
        ValueError: ``setting`` is neither ``"auto"`` nor an int >= 1.
    """
    checked = validate_prefetch_factor(setting)
    if num_workers <= 0:
        return None
    if checked == PREFETCH_AUTO:
        subjects_per_refill = _ceil_div(queue_length, samples_per_volume)
        return max(TORCH_DEFAULT_PREFETCH, _ceil_div(subjects_per_refill, num_workers))
    return int(checked)
