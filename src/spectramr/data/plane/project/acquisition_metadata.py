"""``LoadAcquisitionMetadata``: a Python step by design (it reads sidecar files through the
readers and builds a Python dict); the reads and the attach are ``data/scan_sidecars.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from spectramr.data.plane.transform import Transform
from spectramr.data.scan_sidecars import _PUBLISHED_FIELDS, attach_acquisition_metadata

if TYPE_CHECKING:
    from spectramr.config.schemas.data import AcquisitionMetadataConfigSchema


class LoadAcquisitionMetadata(Transform):
    def __init__(self, config: AcquisitionMetadataConfigSchema, *, publish_params: bool = False):
        super().__init__()
        self.config = config
        self.publish_params = publish_params
        if publish_params:
            missing = sorted(set(_PUBLISHED_FIELDS) - set(config.fields))
            if missing:
                raise ValueError(
                    "data.expose.acquisition_params needs acquisition_metadata.fields to "
                    f"include {list(_PUBLISHED_FIELDS)}; missing {missing}."
                )

    apply_transform = attach_acquisition_metadata
