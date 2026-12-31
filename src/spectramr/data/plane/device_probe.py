"""Whether a device runs a transform chain on a dataset's items, asked of item 0 at the build.

Some refusals depend on the item, not on the stage's name: a Python step may leave one dataset
unchanged and resample another, and a stage may take no complex image, which the device says only
when the stage runs. Asked here, they put the loader on its host chain instead of ending the run.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator
from typing import Any

from spectramr.data.plane import draws
from spectramr.data.plane.compose import call_owned
from spectramr.data.plane.image_names import record_names
from spectramr.data.plane.project.volume_step import VolumeStep

__all__ = ["refused_item"]


def _leaves(member: Any) -> Iterator[Any]:
    """The stages of ``member``, each with its gate open, so the answer hangs on no draw."""
    nested = getattr(member, "transforms", None) or getattr(member, "transforms_dict", ())
    if nested:
        for one in nested:
            yield from _leaves(one)
        return
    leaf = copy.copy(member)
    # ``probability`` gates every transform; ``RandomFlip`` also gates each axis.
    for gate in {"probability", *(k for k in vars(leaf) if k.endswith("_probability"))}:
        setattr(leaf, gate, 1.0)
    yield leaf


def refused_item(
    view: Any, chain: Any, role: str, attempt: Callable[[Any, Any], None]
) -> str | None:
    """Why the device cannot run ``chain`` on item 0 of ``view``, or None. The item is walked on
    the host; ``attempt(stage, item)`` runs one stage on the device."""
    with draws.draw_scope("device_chain.probe", role=role):
        subject = view[0]
        record_names(subject)
        for member in chain.transforms:
            if isinstance(member, VolumeStep):
                # A fit of seconds to minutes; it refuses on every device what it refuses here.
                subject = call_owned(member.outlined(), subject)
                continue
            keeps = vars(type(member)).get("_plane_keeps")
            if keeps is not None:
                images = subject.get_images_dict(intensity_only=False)
                seen = {k: (tuple(i.data.shape), i.affine) for k, i in images.items()}
                if not keeps(member, seen):
                    return f"{type(member).__name__} changes the items of this dataset"
            for leaf in _leaves(member) if keeps is None else ():
                try:
                    attempt(leaf, subject)
                except NotImplementedError as refusal:
                    return str(refusal)
            subject = call_owned(member, subject)
    return None
