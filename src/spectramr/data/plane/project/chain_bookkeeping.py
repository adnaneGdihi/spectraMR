"""The chain's bookkeeping members.

``_NoOpTransform``, ``_SyncSubjectAttributes`` and ``_KSpaceToInputTransform`` are Rust stages
(``transforms::project::bookkeeping``). ``_ValDebugStats`` is a Python step: all it does is call
the Python logger, with the owner's messages.
"""

from __future__ import annotations

import logging

from spectramr.data.plane._native import native
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import NativeStage, Transform

logger = logging.getLogger(__name__)


class _NoOpTransform(NativeStage, Transform):
    _plane_stage = "_NoOpTransform"


class _SyncSubjectAttributes(NativeStage, Transform):
    _plane_stage = "_SyncSubjectAttributes"


class _ValDebugStats(Transform):
    def _plane_keeps(self, images: dict) -> bool:
        """It changes no image. On the device its statistics are not logged: they would wait for it."""
        return True

    def apply_transform(self, subject: Subject) -> Subject:
        """Log stats for the ``input``/``target`` images and return the subject."""
        if not logger.isEnabledFor(logging.DEBUG):
            return subject
        for k in subject.get_images_names():
            if k in ["input", "target"]:
                data = subject[k].data
                if data.is_complex():
                    mag = data.abs()
                    logger.debug(
                        f"[VAL-DEBUG] {k} (magnitude): min={mag.min():.2f}, "
                        f"max={mag.max():.2f}, mean={mag.mean():.2f}"
                    )
                else:
                    logger.debug(
                        f"[VAL-DEBUG] {k}: min={data.min():.2f}, max={data.max():.2f}, "
                        f"mean={data.mean():.2f}"
                    )
        return subject


class _KSpaceToInputTransform(Transform):
    # New images share the source's tensor, so a copying call takes the deep copy, not the
    # copy-on-write one (no _plane_native_apply).
    _plane_stage = "_KSpaceToInputTransform"

    def apply_transform(self, subject: Subject) -> Subject:
        return native.plane_stage_apply(self, subject)
