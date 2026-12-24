"""``resize`` as a declared ``data.processing.transforms`` entry: the plane's ``Resize`` itself,
so the plan names a stage Rust lists. Its options are checked in ``chain.declared_resize``."""

from __future__ import annotations

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane.resample import Resize

register_transform("resize", randomness="none", placement="geometry", modifies=("input", "target"))(
    Resize
)
