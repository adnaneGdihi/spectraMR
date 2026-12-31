"""ESPIRiT maps of the slices a queue visit draws, instead of every slice of the volume.

``espirit_sensitivity`` estimates each slice on its own, so the maps of a full-plane depth-1
patch are the crop of the volume's maps, bit for bit. :func:`plan_slice_maps` decides once, when
the queue is built, whether the arm allows it; the queue then loads its subjects through
:attr:`SliceMaps.view`, whose chain stamps the calibration source and the whole volume's
``espirit_acs_sampled_fraction`` where the stage stood, and :meth:`SliceMaps.finish` runs the
stage on the drawn patches, on the worker thread that cropped them. The dataset the caller holds
is not changed: a snapshot trace, a patch-fit probe or any other ``dataset[i]`` gets whole-volume
maps, as validation does.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from spectramr.data.plane import draws
from spectramr.data.plane._native import native
from spectramr.data.plane.constants import LOCATION
from spectramr.data.plane.project.chain_bookkeeping import _SyncSubjectAttributes
from spectramr.data.plane.project.espirit_sensitivity import ESPIRiTSensitivityTransform
from spectramr.data.plane.project.traced_compose import TracedCompose
from spectramr.data.plane.samplers import UniformSampler
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import Transform
from spectramr.data.plane_spec.header_layouts import first_per_layout, header_layouts
from spectramr.data.precision import active_precision
from spectramr.data.stage_common.stage_keys import COIL_MAPS_KEY
from spectramr.data.subject_keys import ACS_SAMPLED_FRACTION_KEY, CALIBRATION_SOURCE_KEY
from spectramr.infrastructure.physics.coil_sensitivity import espirit_acs_window

__all__ = ["SliceMaps", "plan_slice_maps"]

logger = logging.getLogger(__name__)
_MAPS = (COIL_MAPS_KEY, "sensitivity")


class _PlaneMismatchError(RuntimeError):
    """A volume whose plane the patch does not cover reached the slice-wise path."""


def _sampled_fraction(k: torch.Tensor, acs_size: int) -> torch.Tensor:
    """The stage's ``espirit_acs_sampled_fraction`` of ``(C, H, W, D)`` k-space."""
    rows, cols = espirit_acs_window(k.shape[1], k.shape[2], acs_size)
    acquired = k[:, rows, cols] != 0
    if not k.is_complex():  # (re, im) channel pairs
        acquired = acquired.unflatten(0, (-1, 2)).any(1)
    total = torch.tensor(acquired.numel(), dtype=torch.float32)
    return acquired.sum().to(torch.float32) / total


class _StampedESPIRiT(Transform):
    """``stage``'s place in the chain: its stamps, the maps left to :meth:`SliceMaps.finish`."""

    def __init__(self, stage: ESPIRiTSensitivityTransform, plane: tuple[int, int]) -> None:
        super().__init__(copy=stage.copy)
        self.stage, self.plane = stage, plane

    @property
    def name(self) -> str:
        return self.stage.name

    def apply_transform(self, subject: Subject) -> Subject:
        source = next((key for key in self.stage.keys if key in subject), None)
        k = None if source is None else subject[source].data
        # Maps already served, no source, or combined coils: the stage checks, skips or raises.
        if k is None or COIL_MAPS_KEY in subject or not (k.is_complex() or k.shape[0] % 2 == 0):
            return self.stage.apply_transform(subject)
        if tuple(k.shape[1:3]) != self.plane:
            raise _PlaneMismatchError(
                f"espirit_sensitivity on drawn slices: a volume's plane is {tuple(k.shape[1:3])} "
                f"but every volume was {self.plane} when the queue was built; a transform before "
                "it changes the plane from one draw to the next"
            )
        subject[CALIBRATION_SOURCE_KEY] = source
        subject[ACS_SAMPLED_FRACTION_KEY] = _sampled_fraction(k, self.stage.acs_size)
        return subject

    #: Writes no voxel, so the caller need not copy the subject's shared buffers first.
    _plane_native_apply = apply_transform


@dataclass
class SliceMaps:
    """Where the maps of a queue's patches are estimated; ``stage`` None: on the whole volume."""

    reason: str
    stage: ESPIRiTSensitivityTransform | None = None
    view: Any = None

    def collate(self, batch: list[list[Subject]]) -> list[Subject]:
        """The visit of a one-subject ``batch``, its maps estimated."""
        return self.finish(batch[0])

    def finish(self, patches: list[Subject]) -> list[Subject]:
        """``patches`` with their maps, one estimate per distinct slice."""
        done: dict[tuple[int, ...], Subject] = {}
        for patch in patches:
            if COIL_MAPS_KEY in patch or CALIBRATION_SOURCE_KEY not in patch:
                continue
            location, fraction = patch.pop(LOCATION), patch[ACS_SAMPLED_FRACTION_KEY]
            twin = done.setdefault(tuple(location.tolist()), patch)
            if twin is patch:
                native.plane_stage_apply(self.stage, patch)
                patch[ACS_SAMPLED_FRACTION_KEY] = fraction  # the volume's, not this slice's
            else:
                for key in _MAPS:
                    patch[key] = copy.deepcopy(twin[key])
            patch[LOCATION] = location  # last, where the sampler puts it
            patch.update_attributes()
        return patches

    def provenance(self) -> dict[str, str]:
        where = "whole_volume" if self.stage is None else "drawn_slices"
        return {"estimated_on": where, "reason": self.reason}


def _refusal(dataset: Any, members: Sequence[Any], at: int, sampler: Any, depth: int) -> str | None:
    """Why the maps must be estimated on the whole volume, from the built objects alone."""
    from spectramr.data.plane.datasets.universal import UniversalMRIDataset

    after = [type(m).__name__ for m in members[at + 1 :] if type(m) is not _SyncSubjectAttributes]
    if after:
        return f"{', '.join(after)} runs after the maps"
    if type(dataset) is not UniversalMRIDataset:
        return f"{type(dataset).__name__} is not UniversalMRIDataset"
    if type(sampler) is not UniformSampler:
        return f"{type(sampler).__name__} may read the maps"
    if depth != 1:
        return f"the patch is {depth} slices deep"
    if active_precision().mode != "single":
        return f"the chain runs in {active_precision().mode} precision"
    if members[at].cache_max_mb:
        return "the stage caches whole-volume maps"
    return None


def _view(dataset: Any, at: int, plane: tuple[int, int]) -> Any:
    """A shallow copy of ``dataset`` whose chain stamps, and does not estimate, at ``at``."""
    chain = copy.copy(dataset.transform)
    chain.transforms = list(chain.transforms)
    chain.transforms[at] = _StampedESPIRiT(chain.transforms[at], plane)
    view = copy.copy(dataset)
    view.transform = chain
    return view


def _covers_every_plane(dataset: Any, view: Any) -> str | None:
    """None when the chain leaves every volume with the patch's plane, else why it is not known.
    One volume per distinct header layout is loaded through ``view``."""
    layouts = header_layouts(dataset)
    if not layouts or None in layouts:
        return "a file header does not tell the plane of its volume"
    with draws.draw_scope("queue.slice_maps", role="train"):
        for i in first_per_layout([key for _, key in layouts]).values():
            try:
                view[i]
            except _PlaneMismatchError:
                return f"the patch is not the full plane of a file of extent {layouts[i][0][0]}"
    return None


def plan_slice_maps(dataset: Any, sampler: Any) -> SliceMaps | None:
    """Where the queue over ``dataset`` estimates ESPIRiT maps; None when its chain has none."""
    chain = getattr(dataset, "transform", None)
    members = chain.transforms if isinstance(chain, TracedCompose) else []
    at = [i for i, m in enumerate(members) if type(m) is ESPIRiTSensitivityTransform]
    if not at:
        return None
    height, width, depth = sampler._size()
    view = _view(dataset, at[0], (height, width))
    reason = _refusal(dataset, members, at[0], sampler, depth) or _covers_every_plane(dataset, view)
    if reason:
        plan = SliceMaps(reason)
    else:
        plan = SliceMaps("full-plane patches of depth 1", members[at[0]], view)
    logger.info("[QUEUE] ESPIRiT maps: %s", plan.provenance())
    return plan
