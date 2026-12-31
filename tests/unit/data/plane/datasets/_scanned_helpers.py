"""A tiny fastMRI-named tree of head phantoms for the ``scanner_twin.scan`` tests."""

from __future__ import annotations

import h5py
import numpy as np

from spectramr.config.schemas.data import ScannerTwinConfigSchema

N, SLICES = 64, 3
PROTOCOL = {"family": "spin_echo", "tr_ms": 500, "te_ms": 15}
_HEADER = """<?xml version="1.0"?><ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">
<acquisitionSystemInformation><systemFieldStrength_T>{field}</systemFieldStrength_T>
</acquisitionSystemInformation><encoding><encodedSpace><matrixSize><x>64</x><y>64</y><z>1</z>
</matrixSize><fieldOfView_mm><x>220</x><y>220</y><z>5</z></fieldOfView_mm></encodedSpace>
<reconSpace><matrixSize><x>64</x><y>64</y><z>1</z></matrixSize><fieldOfView_mm><x>220</x>
<y>220</y><z>5</z></fieldOfView_mm></reconSpace><trajectory>cartesian</trajectory></encoding>
</ismrmrdHeader>"""


def phantom(n: int = N) -> np.ndarray:
    """Scalp, skull, a brain striped with grey and white matter, and two dark ventricles."""
    y, x = np.mgrid[-1 : 1 : n * 1j, -1 : 1 : n * 1j]
    r = np.hypot(x / 0.9, y / 0.95)
    image = np.zeros((n, n), np.float32)
    image[r < 1.0] = 150.0
    image[r < 0.82] = 20.0
    brain = r < 0.74
    image[brain] = np.where(np.sin(12 * np.pi * x) > 0, 110.0, 80.0)[brain]
    for side in (-0.2, 0.2):
        image[np.hypot(x - side, y) < 0.12] = 30.0
    return image


def tree(root, people: int = 12, contrasts=("AXT1",), field: float = 2.89) -> str:
    out = root / "multicoil_train"
    out.mkdir(parents=True)
    (root / "sim2rank_data").mkdir()  # the profile excludes it by name
    for person in range(people):
        for number, contrast in enumerate(contrasts):
            name = f"file_brain_{contrast}_200_{6000000 + person}.h5"
            image = phantom() * (1.0 + 0.3 * number)
            with h5py.File(out / name, "w") as f:
                f["reconstruction_rss"] = np.stack([image] * SLICES)
                f["ismrmrd_header"] = _HEADER.format(field=field)
    return str(root)


def config(root: str, **scan) -> ScannerTwinConfigSchema:
    contrasts = scan.pop("contrasts", {"AXT1": PROTOCOL})
    block = {
        "object": "frozen",
        "field_t": 3.0,
        "slices": [0, SLICES - 1],
        "sources": {"brain": {"root": root, "profile": "brain_fastmri", "contrasts": contrasts}},
    } | scan
    return ScannerTwinConfigSchema(
        matrix=32,
        patients=["brain/scan"],
        protocols={"t1w": {"tr_ms": 500, "te_ms": 15}},
        protocol_of={"brain": ["t1w"]},
        scan=block,
    )
