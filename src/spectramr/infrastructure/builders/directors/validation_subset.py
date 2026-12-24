"""The capped-validation subsample of the data pipeline director."""

import logging

logger = logging.getLogger(__name__)


def strided_validation_subset(val_ds, validation_cfg, val_batch_size):
    """Spread a CAPPED validation subsample across the dataset (#171).

    ``validation.num_validation_batches`` / ``num_samples`` cap the val loop by
    stopping after the first N *contiguous* batches (``pipelines/train.py``). On
    an unshuffled loader that grades the first N adjacent slices of one volume —
    usually background at the top of an axial stack — so the tissue-segmentation
    metrics warn that every target brain mask is (almost) empty. Wrapping
    ``val_ds`` in a deterministic strided ``Subset`` keeps the SAME compute budget
    (only the kept samples load) while the kept slices span the whole set
    (multiple volumes / slice positions), so background-only batches stop
    dominating the average.

    Returns ``val_ds`` unchanged — byte-identical full-val behavior — when
    validation is uncapped, the dataset has no ``__len__`` (iterable), or the cap
    would keep everything. Extracted as a pure helper so it is unit-testable
    without building a real pipeline.
    """
    if validation_cfg is None:
        return val_ds

    batch = max(1, int(val_batch_size or 1))
    n_batches = validation_cfg.loader.num_batches if validation_cfg else None
    if n_batches is not None:
        target = max(1, int(n_batches)) * batch
    else:
        n_samples = validation_cfg.loader.num_samples if validation_cfg else None
        target = int(n_samples) if n_samples is not None else None
    if target is None or target < 1:
        return val_ds

    try:
        total = len(val_ds)
    except TypeError:
        # Iterable-style dataset with no length → cannot stride deterministically.
        return val_ds
    if total <= target:
        return val_ds  # the cap keeps everything; nothing to spread.

    from torch.utils.data import Subset

    # Endpoint-inclusive spread, NOT a fixed stride truncated to length (#171
    # residual). `range(0, total, total // target)[:target]` starts correctly but
    # the integer stride rounds DOWN, so it exhausts `target` samples before
    # reaching the end and the tail is unreachable -- deterministically, every
    # epoch, on every arm. At total=1000, target=300 the stride is 3, so the last
    # kept index is 897 and the final 10.2% of the validation set is never graded.
    # Smaller ratios are worse (total=10, target=3 loses 30%).
    #
    # The endpoint form pins the first and last sample and distributes the rest
    # evenly between them. `set` before `sorted` because rounding can collide when
    # target approaches total; that makes the realised count a MAXIMUM rather than
    # an exact figure, which is why it is logged rather than assumed.
    if target <= 1:
        indices = [0]
    else:
        indices = sorted({round(i * (total - 1) / (target - 1)) for i in range(target)})

    logger.info(
        "[DATASET] Strided validation subset: %d of %d samples (first=%d, last=%d, requested=%d)",
        len(indices),
        total,
        indices[0],
        indices[-1],
        target,
    )
    return Subset(val_ds, indices)
