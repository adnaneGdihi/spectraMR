"""Diffusion through ``spectramr analyse``: gradient tables, tensors, orientations, tracks."""

import numpy as np

from tests.unit.infrastructure.analysis._route import analyse, nifti, text

ISO = np.diag([2.0, 2.0, 2.0, 1.0])


def _directions(n: int) -> np.ndarray:
    from spectramr_io.diffusion.sphere import hemisphere

    return hemisphere(n)


def _inputs(folder, signal: np.ndarray, bvals: np.ndarray, bvecs_fsl: np.ndarray) -> dict:
    """``signal (X, Y, Z, N)`` with its table written as FSL writes it."""
    bvec = "\n".join(" ".join(f"{v:.8f}" for v in row) for row in bvecs_fsl.T)
    return {
        "dwi": {"kind": "series", "path": nifti(folder, "dwi", signal, ISO)},
        "table": {
            "kind": "gradients",
            "path": text(folder, "dwi.bval", " ".join(f"{b:g}" for b in bvals)),
            "bvec": text(folder, "dwi.bvec", bvec),
        },
    }


READS = {"series": "dwi", "gradients": "table"}


def test_kurtosis_and_noddi_of_a_known_tensor(tmp_path) -> None:
    g = np.concatenate([np.zeros((2, 3)), _directions(20), _directions(20)])
    b = np.concatenate([[0, 0], np.full(20, 1000.0), np.full(20, 2000.0)])
    d, k = 1e-3, 0.8
    signal = 500 * np.exp(-b * d + b**2 * d**2 * k / 6)
    volume = np.broadcast_to(signal, (3, 3, 2, len(b)))
    steps = [
        {"name": "kurtosis", "reads": READS},
        {"name": "noddi", "reads": READS},
    ]
    done = analyse(tmp_path, _inputs(tmp_path, volume, b, g), steps)
    assert done.code == 0
    np.testing.assert_allclose(done.image("kurtosis.md"), d, rtol=1e-3)
    np.testing.assert_allclose(done.image("kurtosis.mk"), k, rtol=1e-2)
    assert done.image("kurtosis.valid").all()
    assert done.image("kurtosis.kurtosis_tensor").shape == (3, 3, 2, 15)
    assert done.image("noddi.odi").min() > 0.9  # no preferred direction


def test_a_fibre_along_x_is_tracked_from_response_to_streamlines(tmp_path) -> None:
    """The table is in voxel axes with FSL's sign, so a wrong conversion turns the tracks."""
    direction = np.array([0.8, 0.6, 0.0])  # RAS voxel axes, in the x-y plane
    g = np.concatenate([np.zeros((2, 3)), _directions(45)])
    b = np.concatenate([[0, 0], np.full(45, 3000.0)])
    along = np.exp(-b * (2e-4 + 1.5e-3 * (g @ direction) ** 2))
    shape = (16, 16, 3)
    volume = np.broadcast_to(1000 * along, (*shape, len(b)))
    seeds = np.zeros(shape, "uint8")
    seeds[8, 8, 1] = 1
    fsl = g * [-1, 1, 1]  # ISO has a positive determinant
    inputs = _inputs(tmp_path, volume, b, fsl) | {
        "seeds": {"kind": "mask", "path": nifti(tmp_path, "seeds", seeds, ISO)}
    }
    steps = [
        {"name": "response", "reads": READS, "options": {"voxel_count": 20}},
        {"name": "csd", "reads": {**READS, "response": "response.response"}},
        {"name": "peaks", "reads": {"fod": "csd.fod"}, "options": {"count": 1}},
        {"name": "track", "reads": {"peaks": "peaks.peaks", "seeds": "seeds"}},
        {
            "name": "track_fod",
            "reads": {"fod": "csd.fod", "seeds": "seeds"},
            "options": {"seed": 3, "per_voxel": 5},
        },
    ]
    done = analyse(tmp_path, inputs, steps)
    assert done.code == 0
    peak = done.image("peaks.peaks")[8, 8, 1]
    lps = direction * [-1, -1, 1]
    assert abs(peak @ lps) / np.linalg.norm(peak) > 0.995
    import nibabel as nib

    [line] = nib.streamlines.load(done.path("track.streamlines", ".tck")).streamlines
    whole = line[-1] - line[0]
    assert abs(whole @ direction) / np.linalg.norm(whole) > 0.995 and np.linalg.norm(whole) > 20
    np.testing.assert_allclose(np.linalg.norm(line - [16, 16, 2], axis=1).min(), 0, atol=0.6)
    assert done.json("track_fod.report")["streamlines"] == 5


def test_correct_diffusion_undoes_a_shift_and_writes_the_table(tmp_path) -> None:
    at = np.stack(np.meshgrid(*[np.arange(20.0)] * 3, indexing="ij"), -1)

    def head(shift: float) -> np.ndarray:
        parts = [((9, 10, 9), 4.0, 100), ((13, 7, 12), 2.5, 70), ((6, 13, 7), 2.0, 60)]
        return sum(
            a * np.exp(-((at - c - [shift, 0, 0]) ** 2).sum(-1) / (2 * s * s))  # ty: ignore[unsupported-operator]
            for c, s, a in parts
        )

    series = np.stack([head(0), 0.6 * head(1.0), 0.5 * head(-1.0)], -1)
    b, g = np.array([0.0, 1000, 1000]), np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]])
    steps = [{"name": "correct_diffusion", "reads": READS, "options": {"kind": "rigid"}}]
    done = analyse(tmp_path, _inputs(tmp_path, series, b, g), steps)
    assert done.code == 0
    moved = done.image("correct_diffusion.series")[4:16, 4:16, 4:16, 1]
    assert np.abs(moved - 0.6 * head(0)[4:16, 4:16, 4:16]).max() < 3
    bvec = np.loadtxt(done.root / "correct_diffusion" / "gradients.bvec").T
    np.testing.assert_allclose(bvec, g, atol=0.05)
    np.testing.assert_allclose(np.loadtxt(done.path("correct_diffusion.gradients", ".bval")), b)
