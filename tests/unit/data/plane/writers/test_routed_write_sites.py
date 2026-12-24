"""The write sites routed through ``WriterService`` fire and write what they wrote under the
retired Python backend (``owner_frozen.json``).

Sites: the held-out slice panels (one PNG per test slice), the disentangled validation grids
(two PNGs per validation pass on the training thread) and the two NIfTI exporters in
``data/nifti_export.py``. Each is driven through its own entry point, never the dispatch alone.
The spy sits on the encoder registry, so a site that writes without the service records nothing.
"""

from __future__ import annotations

import contextlib

import numpy as np
import pytest
import torch

from spectramr.data.nifti_export import (
    VoxelGeometry,
    write_slice_first_nifti,
    write_slice_last_nifti,
)
from spectramr.data.plane._native import native
from spectramr.data.plane.writers import registry, service
from spectramr.data.plane.writers.service import WriterService
from spectramr.infrastructure.reporting.test_split.degradation_guard import DegradationGuard
from spectramr.infrastructure.reporting.test_split.slice_writer import HeldOutSliceWriter
from spectramr.infrastructure.training.strategies.disentangled_strategy import (
    DisentangledTrainingStrategy,
)
from tests.unit.data.plane.writers._frozen import digest, frozen
from tests.unit.infrastructure.training.strategies.test_disentangled_strategy import (
    TestValidationImageDirIsARealPath as _DisentangledFixture,
)
from tests.utils import nifti_fixture as nii
from tests.utils.png_fixture import open_png, write_png

pytestmark = pytest.mark.unit
_FORMATS = {"png": "png", "image": "png_grid", "nifti": "nifti_gz"}


def _slice_site(out) -> list:
    g = torch.Generator().manual_seed(0)
    views = [torch.rand(2, 1, 16, 12, generator=g) for _ in range(3)]
    mask = torch.zeros(2, 1, 16, 12)
    mask[..., ::4] = 1
    batch = {"mask": mask, "subject_id": ["s1", "s2"], "slice_index": torch.tensor([3, 4])}
    HeldOutSliceWriter(out, DegradationGuard(4.0)).observe(
        input_view=views[0], pred_view=views[1], target_view=views[2],
        batch_data=batch, batch_index=0,
    )  # fmt: skip
    return sorted(out.glob("*.png"))


def _disentangled_site(out) -> list:
    torch.manual_seed(0)
    out.mkdir(parents=True, exist_ok=True)
    x = torch.rand(1, 1, 8, 8) * 2 - 1
    strategy = _DisentangledFixture._mock_self(str(out))
    strategy._global_step = 7
    DisentangledTrainingStrategy.validation_step(
        strategy,
        batch={"input": x, "target": x}, input_batch=x, target_batch=x,
    )  # fmt: skip
    return sorted((out / "val_images").glob("*.png"))


def _geometry(s=3, h=10, w=6) -> VoxelGeometry:
    return VoxelGeometry(2.5, 0.8, 0.9, s, h, w, True, "test")


def _volume() -> torch.Tensor:
    return torch.rand(3, 10, 6, generator=torch.Generator().manual_seed(1))


def _nifti_site(out) -> list:
    out.mkdir(parents=True, exist_ok=True)
    return [
        write_slice_last_nifti(out / "last.nii.gz", _volume(), _geometry()),
        write_slice_first_nifti(out / "first.nii.gz", _volume(), _geometry()),
    ]


# (site, dispatch table it must reach, how many files one call writes)
SITES = {
    "slice_panels": (_slice_site, "png", 2),
    "disentangled_val": (_disentangled_site, "image", 2),
    "nifti_export": (_nifti_site, "nifti", 2),
}


@pytest.fixture
def spy(monkeypatch):
    """Record every encoder the registry hands out, keyed by kind."""
    seen: list[str] = []
    for kind, fmt in _FORMATS.items():
        fn = registry._ENCODERS[fmt]

        def record(*args, _fn=fn, _kind=kind, **kwargs):
            seen.append(_kind)
            return _fn(*args, **kwargs)

        monkeypatch.setitem(registry._ENCODERS, fmt, record)
    return seen


def run_site(site: str, root) -> list:
    paths = SITES[site][0](root)
    assert len(paths) == SITES[site][2], f"{site} wrote {[p.name for p in paths]}"
    return paths


def observe_site(site: str, root) -> list:
    out = []
    for path in run_site(site, root):
        if str(path).endswith(".nii.gz"):
            img = nii.load(path)
            out.append([path.name, np.asarray(img.dataobj), img.affine, img.header.get_zooms()])
        else:
            img = open_png(path)
            out.append([path.name, img.mode, img.size, np.asarray(img)])
    return out


def check_fires(site, root, spy) -> None:
    run_site(site, root)
    assert spy and set(spy) == {SITES[site][1]}, spy


def check_failure_leaves_nothing(site, root) -> None:
    # The slice and NIfTI sites raise; the disentangled site logs and continues.
    with contextlib.suppress(OSError):
        SITES[site][0](root)
    left = [p for p in root.rglob("*") if p.is_file()]
    assert left == [], left


@pytest.mark.parametrize("site", sorted(SITES))
def test_the_site_fires_through_the_service(site, tmp_path, spy):
    check_fires(site, tmp_path, spy)


@pytest.mark.parametrize("site", sorted(SITES))
def test_the_site_writes_what_the_python_backend_wrote(site, tmp_path):
    assert digest(observe_site(site, tmp_path)) == frozen(f"site[{site}]")


def test_the_slice_panel_holds_the_rendered_pixels(tmp_path):
    from spectramr.infrastructure.reporting.test_split.slice_writer import magnitude, render_panel

    [first, _] = run_site("slice_panels", tmp_path)
    g = torch.Generator().manual_seed(0)
    views = [magnitude(torch.rand(2, 1, 16, 12, generator=g)) for _ in range(3)]
    expected = render_panel(views[0][0], views[1][0], views[2][0])
    np.testing.assert_array_equal(np.asarray(open_png(first)), expected)


def _native_writers_fail(monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise OSError("injected failure at the native writer")

    for name in ("write_png", "write_nifti"):
        monkeypatch.setattr(native, name, fail)


@pytest.mark.parametrize("site", sorted(SITES))
def test_a_failed_write_leaves_no_final_file_and_no_temp(site, tmp_path, monkeypatch):
    _native_writers_fail(monkeypatch)
    check_failure_leaves_nothing(site, tmp_path)


# Planted violations: each detector above must turn red on its shape (rule 15).


class _Bypass:
    """A writer with the service's surface that writes straight to disk, past the registry."""

    backend = "native"
    cast = staticmethod(WriterService.cast)

    @staticmethod
    def write_image(path, array, **_):
        write_png(path, array)

    @staticmethod
    def write_image_grid(path, tensor, **grid):
        from torchvision.utils import save_image

        save_image(tensor, path, **grid)

    @staticmethod
    def write_volume(path, array, affine=None, **_):
        nii.save(nii.Nifti1Image(np.asarray(array), np.eye(4)), str(path))


def _bypass(monkeypatch) -> None:
    monkeypatch.setattr(service, "WRITER", _Bypass())  # every site reads it at call time


@pytest.mark.parametrize("site", sorted(SITES))
def test_planted_a_site_that_bypasses_the_dispatch_is_caught(site, tmp_path, monkeypatch, spy):
    _bypass(monkeypatch)
    with pytest.raises(AssertionError, match=r"^\[\]"):
        check_fires(site, tmp_path, spy)


@pytest.mark.parametrize("site", sorted(SITES))
def test_planted_a_native_encoder_one_value_off_is_caught(site, tmp_path, monkeypatch):
    real_png, real_nifti = native.write_png, native.write_nifti

    def png_off(path, pixels, *args):
        flipped = pixels.copy()
        flipped.flat[0] ^= 1
        real_png(path, flipped, *args)

    def nifti_off(path, array, *args, **kwargs):
        moved = np.array(array)
        moved.flat[0] += 1
        real_nifti(path, moved, *args, **kwargs)

    monkeypatch.setattr(native, "write_png", png_off)
    monkeypatch.setattr(native, "write_nifti", nifti_off)
    assert digest(observe_site(site, tmp_path)) != frozen(f"site[{site}]")
