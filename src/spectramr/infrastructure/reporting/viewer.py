"""Open result volumes in a viewer installed on this machine; nothing is downloaded or uploaded."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path


def _itksnap(image: str, overlays: list[str], segmentation: str | None) -> list[str]:
    args = ["-g", image]
    args += ["-o", *overlays] if overlays else []
    return args + (["-s", segmentation] if segmentation else [])


def _fsleyes(image: str, overlays: list[str], segmentation: str | None) -> list[str]:
    label = [segmentation, "-ot", "label"] if segmentation else []
    return [image, *overlays, *label]


#: viewer name -> its arguments for (image, overlays, segmentation), in order of preference.
VIEWERS: dict[str, Callable[[str, list[str], str | None], list[str]]] = {
    "itksnap": _itksnap,
    "fsleyes": _fsleyes,
}


def viewer_command(
    image: Path,
    overlays: Sequence[Path] = (),
    segmentation: Path | None = None,
    viewer: str | None = None,
) -> list[str]:
    """The command line that opens ``image``.

    Raises:
        ValueError: an unknown viewer.
        FileNotFoundError: a volume or the viewer is missing.
    """
    if viewer is not None and viewer not in VIEWERS:
        raise ValueError(f"unknown viewer {viewer!r}; known: {list(VIEWERS)}")
    for path in (image, *overlays, *([segmentation] if segmentation else [])):
        if not Path(path).is_file():
            raise FileNotFoundError(f"no such volume: {path}")
    for name in [viewer] if viewer else VIEWERS:
        if executable := shutil.which(name):
            seg = None if segmentation is None else str(segmentation)
            return [executable, *VIEWERS[name](str(image), [str(o) for o in overlays], seg)]
    raise FileNotFoundError(
        f"none of {[viewer] if viewer else list(VIEWERS)} is on PATH; install one to view volumes"
    )


def open_volumes(
    image: Path,
    overlays: Sequence[Path] = (),
    segmentation: Path | None = None,
    viewer: str | None = None,
) -> int:
    """Run the viewer until it is closed; returns its exit code."""
    command = viewer_command(image, overlays, segmentation, viewer)
    return subprocess.run(command, check=False).returncode
