"""``scripts/precompute_m4raw_noise_covariance.py``: producer of the store the loader reads (#3117).

The oracle is the consumer: the real ``M4RawRepetitionDataset`` is driven over the
directory the script wrote with the loader's own fit forbidden, so a key, a slice
window or a format the two disagree on is a red test, not a worker that refits.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from tests.fixtures import m4raw_slice_volumes as vols
from tests.utils import h5_fixture as h5fx
from tests.utils import manifest_v1 as mv1

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts/precompute_m4raw_noise_covariance.py"


def _load(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location("precompute_m4raw_noise_covariance", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _spec(patients=("2022061001", "2022061002")):
    return [("train", p, "T1", r + 1) for p in patients for r in range(vols.REPS)]


def _writer(seeds: dict[str, int]):
    def write(path: Path) -> None:
        rep = int(path.stem[-2:]) - 1
        with h5fx.File(str(path), "w") as f:
            f.create_dataset("kspace", data=vols.volume(seeds[path.stem[:10]] * 10 + rep))

    return write


@pytest.fixture()
def corpus(tmp_path) -> tuple[Path, Path, list[Path]]:
    manifest = mv1.build_m4raw_manifest(
        tmp_path, _spec(), writer=_writer({"2022061001": 1, "2022061002": 2})
    )
    d = tmp_path / "data" / "multicoil_train" / "multicoil_train"
    return manifest, tmp_path / "sigma", [d / f"{p}_T1{r:02d}.h5" for _, p, _, r in _spec()]


def _r2r(files, root=None, **kw):
    from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset

    return M4RawRepetitionDataset(
        files,
        single_contrast=True,
        coil_processing_mode="none",
        target_mode="r2r",
        n2n_pairing="ordered",
        r2r_covariance_source="self_calibrated",
        slice_level_records=True,
        noise_covariance_root=root,
        **kw,
    )


def test_a_second_run_fits_nothing(corpus, monkeypatch) -> None:
    manifest, out, _ = corpus
    mod = _load(monkeypatch)
    assert mod.main(["--manifest", str(manifest), "--out", str(out)]) == 0
    monkeypatch.setattr(mod, "compute_one", lambda *a: pytest.fail("refit"))
    assert mod.main(["--manifest", str(manifest), "--out", str(out)]) == 0


def test_a_missing_group_raises_unless_fit(corpus, monkeypatch) -> None:
    from spectramr.data.m4raw.noise_covariance_store import NoiseCovarianceMissingError

    manifest, out, files = corpus
    mod = _load(monkeypatch)
    assert mod.main(["--manifest", str(manifest), "--out", str(out), "--limit", "1"]) == 0
    with pytest.raises(NoiseCovarianceMissingError):
        _ = _r2r(files[3:], out)[0]
    with pytest.raises(NotImplementedError, match="noise_covariance_missing='fit'"):
        _r2r(files[3:], out, noise_covariance_missing="fit")[0]


def test_dry_run_writes_nothing(corpus, monkeypatch) -> None:
    manifest, out, _ = corpus
    assert (
        _load(monkeypatch).main(["--manifest", str(manifest), "--out", str(out), "--dry-run"]) == 0
    )
    assert not out.exists()
