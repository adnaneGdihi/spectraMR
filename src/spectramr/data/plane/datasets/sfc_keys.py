"""``SFCConformalFMRIKeysWrapper`` on the plane: the owner's wrapper
(``data/builders/sfc_conformal_fmri_keys_wrapper.py``) with the ``data.expose_*`` keys attached by
``spectramr_io.SfcKeysCore`` on each plane ``Subject``.

The core attaches in place what the flags declare (``conformal_jacobian``, ``cortex_flatten_grid``,
``design_matrix``, ``scanner_id``, ``site_id``, ``field_strength``) and keeps a key the inner item
already carries. The grid and the design matrix take their dtype and batch size from the first
plain tensor of ``image``/``input``/``target``; an image-valued key is not one, so neither is
attached to such an item, as on the owner's ``tio.Subject``. The read-plan identity (``_core``,
``digest``), ``dry_iter`` and ``split_records`` are the inner dataset's: sample ``i`` is the inner
sample ``i`` with keys added.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.builders.sfc_conformal_fmri_keys_wrapper import (
    SFCConformalFMRIKeysWrapper as OwnerWrapper,
)

#: The inner dataset's attributes read through the wrapper (read plan, queue length, split guard).
_FORWARDED = frozenset({"_core", "digest", "dry_iter", "split_records"})


class SFCConformalFMRIKeysWrapper(OwnerWrapper):
    """The owner's wrapper (one ``SfcKeysCore`` call site) over a plane dataset."""

    def __getattr__(self, name: str) -> Any:
        # Only reached for names not set on the wrapper; an absent inner attribute stays absent.
        if name in _FORWARDED and "inner" in self.__dict__:
            return getattr(self.inner, name)
        raise AttributeError(name)


def wrap_declared(
    train_ds: Any, val_ds: Any, sfc_flags: dict[str, bool], physics: Any
) -> tuple[Any, Any]:
    """Each built split in the wrapper when any ``data.expose_*`` flag of ``sfc_flags`` (the
    director's resolution) is set, as the owner declares ``sfc_keys``; unchanged otherwise. The
    ``field_strength`` default is ``physics.field_strength``, as the owner's."""
    if not any(sfc_flags.values()):
        return train_ds, val_ds
    default = getattr(physics, "field_strength", None)
    kw = {**sfc_flags, "field_strength_default": default}
    wrapped = [
        None if ds is None else SFCConformalFMRIKeysWrapper(ds, **kw) for ds in (train_ds, val_ds)
    ]
    return wrapped[0], wrapped[1]
