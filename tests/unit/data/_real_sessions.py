"""Synthetic measured sessions: HDF5 files with an ISMRMRD header, their manifest and config."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from spectramr.config.schemas.data.real_sessions import RealSessionsSchema
from spectramr.data.index.manifest_v1 import write_v1
from spectramr.infrastructure.physics.fft_ops import fft2c
from tests.utils import h5_fixture as h5fx

SHAPE = (2, 4, 32, 32)  # slices, coils, rows, columns
ACQUIRED = slice(4, 28)  # the other columns are zero-padded, as in M4Raw
TIMING = {"T1": (500, 18.4, 0, 180), "FLAIR": (7500, 98, 1655, 160)}


def _header(contrast: str, ti: bool) -> bytes:
    tr, te, inv, flip = TIMING[contrast]
    tag = f"<TI>{inv}</TI>" if ti else ""
    return (
        '<?xml version="1.0"?><ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">'
        "<acquisitionSystemInformation><systemFieldStrength_T>0.3</systemFieldStrength_T>"
        "</acquisitionSystemInformation><encoding><encodedSpace><matrixSize><x>32</x><y>32</y>"
        "<z>1</z></matrixSize><fieldOfView_mm><x>240</x><y>240</y><z>5</z></fieldOfView_mm>"
        "</encodedSpace><sliceThickness>5</sliceThickness></encoding>"
        f"<sequenceParameters><TR>{tr}</TR><TE>{te}</TE>{tag}<flipAngle_deg>{flip}</flipAngle_deg>"
        "<echo_train_length>1</echo_train_length></sequenceParameters>"
        "</ismrmrdHeader>"
    ).encode()


def _kspace(subject: int, contrast: str, rep: int) -> np.ndarray:
    yy, xx = torch.meshgrid(*[torch.linspace(-1, 1, 32)] * 2, indexing="ij")
    head = ((xx**2 + yy**2) < 0.7).float() * (2.0 if contrast == "T1" else 1.0)
    coils = torch.stack([torch.complex(1 + 0.4 * d * xx, 0.4 * e * yy) for d, e in
                         ((1, 0), (-1, 0), (0, 1), (0, -1))])  # fmt: skip
    k = fft2c((head * coils).to(torch.complex64)).expand(SHAPE[0], -1, -1, -1).clone()
    gen = torch.Generator().manual_seed(100 * subject + 10 * rep + len(contrast))
    k += 0.02 * torch.randn(SHAPE, dtype=torch.complex64, generator=gen)
    out = torch.zeros(SHAPE, dtype=torch.complex64)
    out[..., ACQUIRED] = k[..., ACQUIRED]
    return out.numpy()


def write_people(root: Path, subjects: int = 2, reps: int = 2, ti: bool = True) -> Path:
    """``subjects`` with a T1 and a FLAIR of ``reps`` repetitions; returns their v1 manifest."""
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for subject in range(subjects):
        for contrast in TIMING:
            for rep in range(1, reps + 1):
                name = f"{subject}_{contrast}{rep:02d}.h5"
                with h5fx.File(str(root / name), "w") as f:
                    f["kspace"] = _kspace(subject, contrast, rep)
                    f["ismrmrd_header"] = _header(contrast, ti or contrast != "T1")
                rows.append({"path": name, "subject_id": str(subject), "contrast": contrast})
    return write_v1(
        "manifest_from_files", root, "m4raw_data_slicechunked", rows, root / "manifest.json"
    )


def sessions_config(manifest: Path | str, **over: object) -> RealSessionsSchema:
    values = {
        "manifest": str(manifest),
        "contrasts": [
            {"contrast": "T1", "protocol": "t1w", "flip_deg": 90},
            {
                "contrast": "FLAIR",
                "protocol": "flair",
                "family": "inversion_recovery",
                "flip_deg": 90,
            },
        ],
        "coil_maps_root": str(Path(manifest).parent / "maps"),
        "coil_maps_contrast": "T1",
        "coil_maps_recipe": "input_repetition",
        "coil_maps_acs_size": 24,
        "coil_maps_missing": "estimate",
        "acceleration": 2.0,
        "center_fraction": 0.25,
        "line_pattern": "equispaced",
        "registration": "none",
    }
    return RealSessionsSchema.model_validate(values | over)
