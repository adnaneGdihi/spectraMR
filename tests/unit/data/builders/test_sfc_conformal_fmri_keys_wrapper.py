"""``SFCConformalFMRIKeysWrapper`` attaching the ``data.expose_*`` keys through
``spectramr_io.SfcKeysCore``."""

from __future__ import annotations

import pickle

import pytest
import torch

from spectramr.data.builders.sfc_conformal_fmri_keys_wrapper import SFCConformalFMRIKeysWrapper


class _One:
    def __init__(self, sample) -> None:
        self.sample = sample

    def __len__(self) -> int:
        return 1

    def __getitem__(self, _idx: int):
        return dict(self.sample) if isinstance(self.sample, dict) else self.sample


def _get(sample, **flags):
    return SFCConformalFMRIKeysWrapper(_One(sample), **flags)[0]


def _image(b: int = 2) -> dict:
    return {"image": torch.randn(b, 1, 8, 8)}


def _recon(b: int = 2) -> dict:
    return {"input": torch.randn(b, 1, 8, 8), "target": torch.randn(b, 1, 8, 8)}


# ── conformal_jacobian: never fabricated ─────────────────────────────────────


@pytest.mark.parametrize("sample", [_image(), _recon(), {"scanner": ["A", "B"]}])
def test_the_jacobian_is_never_fabricated(sample: dict) -> None:
    with pytest.raises(ValueError, match="_conformal_jacobian_override"):
        _get(sample, expose_conformal_jacobian=True)


def test_a_supplied_or_overriding_jacobian_is_assigned_as_is() -> None:
    real = torch.rand(2, 1, 8, 8)
    kept = _get({**_image(), "conformal_jacobian": real}, expose_conformal_jacobian=True)
    assert kept["conformal_jacobian"] is real
    over = _get({**_image(), "_conformal_jacobian_override": real}, expose_conformal_jacobian=True)
    assert over["conformal_jacobian"] is real


# ── cortex_flatten_grid / design_matrix ─────────────────────────────────────


def test_the_grid_is_an_identity_grid_sized_from_the_reference() -> None:
    grid = _get(_recon(3), expose_cortex_flatten_grid=True)["cortex_flatten_grid"]
    lin = torch.linspace(-1, 1, 64)
    assert grid.shape == (3, 64, 64, 2) and grid.dtype == torch.float32
    assert torch.equal(grid[1, 5, :, 0], lin) and torch.equal(grid[1, :, 7, 1], lin)
    both = {"image": torch.randn(3, 1, 8, 8), "input": torch.randn(2, 1, 8, 8)}
    assert _get(both, expose_cortex_flatten_grid=True)["cortex_flatten_grid"].shape[0] == 3


def test_the_design_matrix_is_a_square_wave_regressor() -> None:
    sample = {"input": torch.randn(2, 1, 4, 4, dtype=torch.float64)}
    design = _get(sample, expose_glm_design_matrix=True, glm_design_n_timepoints=16)
    want = torch.zeros(16, dtype=torch.float64)
    want[::8] = 1.0
    assert torch.equal(design["design_matrix"], want.expand(2, 16))


def test_overrides_are_assigned() -> None:
    grid, design = torch.rand(2, 8, 8, 2), torch.rand(2, 5)
    sample = {
        **_image(),
        "_cortex_flatten_grid_override": grid,
        "_design_matrix_override": design,
    }
    out = _get(sample, expose_cortex_flatten_grid=True, expose_glm_design_matrix=True)
    assert out["cortex_flatten_grid"] is grid and out["design_matrix"] is design


# ── scanner_id / site_id / field_strength ───────────────────────────────────


def test_ids_are_pinned_stable_hashes_with_a_zero_default() -> None:
    labels = ["Siemens", "GE"]
    out = _get({**_image(), "scanner": labels}, expose_scanner_id=True, expose_site_id=True)
    assert out["scanner_id"].dtype == torch.long
    assert out["scanner_id"].tolist() == [299, 961]
    assert out["site_id"].tolist() == [0, 0]
    alias = _get({**_image(), "site_id": labels}, expose_site_id=True)
    assert alias["site_id"].tolist() == [299, 961]


def test_a_supplied_id_tensor_is_kept() -> None:
    given = torch.tensor([5, 6])
    out = _get({**_image(), "scanner_id": given, "scanner": ["a", "b"]}, expose_scanner_id=True)
    assert out["scanner_id"] is given


def test_field_strength_from_samples_else_default_else_absent() -> None:
    per = _get({**_image(), "field_strength": [0.3, 3.0]}, expose_field_strength=True)
    assert torch.allclose(per["field_strength"], torch.tensor([0.3, 3.0]))
    default = _get(_image(), expose_field_strength=True, field_strength_default=0.55)
    assert torch.allclose(default["field_strength"], torch.tensor([0.55, 0.55]))
    assert "field_strength" not in _get(_image(), expose_field_strength=True)


# ── wrapper behaviour ───────────────────────────────────────────────────────


def test_no_flag_attaches_nothing_and_non_dict_samples_pass_through() -> None:
    assert set(_get(_image())) == {"image"}
    assert _get((1, 2), expose_site_id=True) == (1, 2)


def test_the_wrapper_pickles_for_spawned_workers() -> None:
    w = SFCConformalFMRIKeysWrapper(_One(_image()), expose_site_id=True)
    assert pickle.loads(pickle.dumps(w))[0]["site_id"].tolist() == [0, 0]
