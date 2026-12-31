"""Reconstruction behind an MRD streaming server.

``spectramr_io.mrd_stream`` owns the protocol and the gridding. A checkpoint is loaded once, before
the server listens, and run through :func:`~spectramr.pipelines.infer.run_inference_pipeline`, one
call per volume. Research software, not for clinical use.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
import torch

from spectramr.config.schemas.inference_adaptation import InferenceAdaptationConfig
from spectramr.core.native_extension import extension_submodule
from spectramr.data.incoming_sessions import IncomingSessions
from spectramr.data.live_exchange import (
    read_session_volume,
    volume_members,
    write_session_input,
)
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics.coil_native import rss
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.pipelines.infer import open_model, run_inference_pipeline
from spectramr.pipelines.infer_chain import LoadedChain
from spectramr.pipelines.infer_session import serves_sessions

logger = logging.getLogger(__name__)

#: ``reconstruct(grids) -> images``: one real ``(phase, readout)`` image per grid, in order.
Reconstructor = Callable[[Sequence[Any]], list[np.ndarray]]


def _mrd() -> Any:
    return extension_submodule("spectramr serve", "mrd_stream", ("MrdServer", "cartesian_grids"))


def zero_filled(device: torch.device) -> Reconstructor:
    """Root sum of squares of the zero-filled coil images, on ``device``."""

    def reconstruct(grids: Sequence[Any]) -> list[np.ndarray]:
        k = torch.from_numpy(np.stack([g.kspace for g in grids])).to(device)
        return list(rss(ifft2c(k), 1, keepdim=False).cpu().numpy())

    return reconstruct


@contextmanager
def _scan_folder(parent: Path | None) -> Generator[Path]:
    """A folder for one volume, removed on the way out. A network drive cannot remove one that
    holds an open file: that is logged, and never replaces the error that led here."""
    folder = Path(tempfile.mkdtemp(prefix="serve-", dir=parent))
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        if folder.exists():
            logger.error("scan data may be left in %s; remove it by hand", folder)


def served_contrast(config: Any, requested: str | None) -> str:
    declared = list(config.data.pairing.contrasts or [])
    if requested is None and len(declared) == 1:
        return declared[0]
    if requested is None or requested not in declared:
        raise ValueError(
            f"serve: --contrast {requested!r} is not one of the arm's data.pairing.contrasts "
            f"{declared}"
        )
    return requested


def checkpoint(
    settings: Any,
    checkpoint_path: Path,
    device: torch.device,
    *,
    axis: str,
    config_path: Path | None = None,
    from_yaml: bool = False,
    contrast: str | None = None,
    oversampling: str | None = None,
    work_dir: Path | None = None,
    adaptation: InferenceAdaptationConfig | None = None,
    chain: LoadedChain | None = None,
) -> Reconstructor:
    """The arm's inference on each volume of the session, with the settled readout ``axis``
    and ``oversampling`` (:mod:`spectramr.data.scan_import.settings`). ``adaptation`` and ``chain``
    are :func:`~spectramr.pipelines.infer.run_inference_pipeline`'s; no weight outlives a volume.

    Raises:
        ValueError: the arm declares no h5 or npy inference output, or the contrast is not its own.
    """
    if serves_sessions(settings):
        raise ConfigurationError(
            "serve reconstructs one contrast at a time, and this arm maps sessions of several: keep "
            "them as session files and run `spectramr infer --input <folder>`"
        )
    modes = settings.data.modes
    output = None if modes is None or modes.infer is None else modes.infer.output
    if output is None or output.format not in ("h5", "npy"):
        raise ValueError("serve needs data.modes.infer.output with format h5 or npy")
    name = served_contrast(settings, contrast)
    if chain is None:
        loaded = open_model(settings, checkpoint_path, device, adaptation=adaptation)
    else:
        loaded = chain.first.opened

    def volume(grids: Sequence[Any]) -> np.ndarray:
        with _scan_folder(work_dir) as tmp:
            source = write_session_input(tmp, name, grids, axis, oversampling)
            with torch.no_grad():
                result = run_inference_pipeline(
                    config_path=config_path,
                    checkpoint_path=checkpoint_path,
                    input_path=source,
                    output_path=tmp / "out",
                    device=str(device),
                    settings=settings,
                    from_yaml=from_yaml,
                    loaded=loaded,
                    adaptation=adaptation,
                    chain=chain,
                )
            written = result["outputs"]
            if len(written) != 1:
                raise ValueError(f"serve returns one output per volume, the arm wrote {written}")
            return read_session_volume(written[0], len(grids), axis)

    def reconstruct(grids: Sequence[Any]) -> list[np.ndarray]:
        images: dict[int, np.ndarray] = {}
        for members in volume_members(grids):
            images.update(zip(members, volume([grids[i] for i in members]), strict=True))
        return [images[i] for i in range(len(grids))]

    return reconstruct


def _attributes(comment: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?><ismrmrdMeta><meta><name>ImageComments</name>'
        f"<value>{escape(comment)}</value></meta></ismrmrdMeta>"
    )


def handler(
    reconstruct: Reconstructor, comment: str, keep: IncomingSessions | None = None
) -> Callable[..., Iterator[Any]]:
    """The MRD session handler: grid the acquisitions, ``keep`` them, reconstruct, return one image per
    grid. A reconstruction that fails loses no scan, and a session that cannot be kept fails after its
    images are sent."""
    mrd = _mrd()
    attributes = _attributes(f"Research use only, not for clinical use. {comment}")

    def handle(config: Any, header: Any, data: Any) -> Iterator[Any]:
        grids = mrd.cartesian_grids(header.xml, data)
        if not grids:
            raise ValueError("the session holds no imaging acquisition")
        lost: Exception | None = None
        if keep is not None:
            try:
                keep.save(header.xml, grids)
            except Exception as exc:
                logger.exception("the session is not kept")
                lost = exc
        for i, (grid, image) in enumerate(zip(grids, reconstruct(grids), strict=True)):
            yield mrd.image_like(
                mrd.crop_to_recon(np.ascontiguousarray(image, np.float32), grid),
                grid,
                attributes,
                image_index=i + 1,
                image_series_index=1,
            )
        if lost is not None:
            raise lost

    return handle


def serve(
    reconstruct: Reconstructor,
    comment: str,
    *,
    host: str = "127.0.0.1",
    port: int = 9002,
    allow_remote: bool = False,
    max_sessions: int | None = None,
    keep: IncomingSessions | None = None,
) -> int:
    """Serve sessions until interrupted, or ``max_sessions``; returns how many failed."""
    mrd = _mrd()
    failed = served = 0
    with mrd.MrdServer(
        handler(reconstruct, comment, keep), host, port, allow_remote=allow_remote
    ) as server:
        logger.info("MRD server on %s (%s)", server.address, comment)
        while max_sessions is None or served < max_sessions:
            failed += not server.serve_one()
            served += 1
    return failed
