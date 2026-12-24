"""``m4raw_coil_map_quality``: the stored ESPIRiT eigenvalue map and its hole fraction.

Pinned: lambda_1 is ~1 inside the coil support and ~0 outside; asking for it
leaves the maps bit-identical; the hole fraction counts in-body pixels below the
threshold and reports an empty slice as absent; a file written before the map
existed reads back as absent; half a pair (flag without tensor or the reverse)
raises.
"""

from __future__ import annotations

import csv

import pytest
import torch

from spectramr.data.m4raw.coil_map_quality import (
    BODY_MASK,
    EIGENVALUE_KEY,
    EIGENVALUE_META_KEY,
    QUALITY_COLUMNS,
    estimate_group_maps_with_eigenvalue,
    load_leading_eigenvalue,
    map_hole_fraction,
    save_coil_maps_with_eigenvalue,
    write_quality_csv,
)
from spectramr.data.m4raw.coil_maps import (
    DEFAULT_RECIPE,
    CoilMapMismatchError,
    estimate_group_maps,
    load_coil_maps,
    save_coil_maps,
)
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.physics.scan_coil_calibration import DEFAULT_CALIBRATION

_S, _C, _N = 2, 4, 32
_DISK_R2 = 0.2  # small enough that the 32x32 grid resolves the support edge


def _body() -> tuple[torch.Tensor, torch.Tensor]:
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, _N), torch.linspace(-1, 1, _N), indexing="ij")
    return xx, yy


def _reps(n: int = 2) -> list[torch.Tensor]:
    """``n`` noiseless repetitions of a 4-coil disk with smooth Gaussian maps."""
    xx, yy = _body()
    centres = [(-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6), (0.6, 0.6)]
    sens = torch.stack([torch.exp(-((xx - a) ** 2 + (yy - b) ** 2)) for a, b in centres])
    sens = (sens / sens.pow(2).sum(0, keepdim=True).sqrt()).to(torch.complex64)
    disk = ((xx**2 + yy**2) < _DISK_R2).to(torch.complex64) * 10.0
    image = (sens * disk).unsqueeze(0).expand(_S, -1, -1, -1)
    return [fft2c(image.clone()) for _ in range(n)]


@pytest.fixture(scope="module")
def estimated() -> tuple[torch.Tensor, torch.Tensor, dict]:
    return estimate_group_maps_with_eigenvalue(_reps(), dict(DEFAULT_CALIBRATION))


class TestTheEigenvalueMap:
    def test_it_is_one_inside_the_support_and_zero_outside(self, estimated) -> None:
        _, lam, _ = estimated
        xx, yy = _body()
        r2 = xx**2 + yy**2
        assert lam.shape == (_S, _N, _N) and lam.dtype == torch.float32
        assert lam[:, r2 < 0.6 * _DISK_R2].mean() > 0.99
        assert lam[:, r2 > 1.2].mean() < 0.1 and lam[:, r2 > 1.2].max() < 0.2

    def test_asking_for_it_leaves_the_maps_unchanged(self, estimated) -> None:
        maps, _, meta = estimated
        bare, bare_meta = estimate_group_maps(_reps(), dict(DEFAULT_CALIBRATION))
        assert torch.equal(bare, maps)
        assert EIGENVALUE_META_KEY not in bare_meta
        assert {k: meta[k] for k in bare_meta} == bare_meta

    def test_meta_carries_one_hole_fraction_per_slice(self, estimated) -> None:
        _, _, meta = estimated
        assert meta[EIGENVALUE_META_KEY] is True
        assert meta["hole_body_mask"] == BODY_MASK
        assert len(meta["map_hole_fraction"]) == _S
        assert all(f is not None and f < 0.05 for f in meta["map_hole_fraction"])


class TestTheHoleFraction:
    def test_a_planted_hole_is_counted(self, estimated) -> None:
        _, lam, _ = estimated
        slices = _reps(1)[0]
        holed = lam.clone()
        holed[0, 12:20, 12:20] = 0.0  # 64 pixels inside the disk
        clean, planted = (map_hole_fraction(m, slices, 0.95) for m in (lam, holed))
        assert planted[0] > clean[0] + 0.05
        assert planted[1] == pytest.approx(clean[1])

    def test_an_empty_slice_is_absent_not_zero(self, estimated) -> None:
        _, lam, _ = estimated
        slices = _reps(1)[0].clone()
        slices[1] = 0
        assert map_hole_fraction(lam, slices, 0.95)[1] is None

    def test_background_noise_is_not_counted_as_a_hole(self) -> None:
        """At low SNR a max-relative mask admits the noise floor, whose lambda_1 is low.

        The scan-calibration phantom (committed M4Raw coil covariance, 31 of 128
        PE columns zero-filled) has no hole; a 10%-of-max body mask reported
        5.3% and 2.7% on it.
        """
        from spectramr.infrastructure.physics.m4raw_noise import single_repetition_covariance

        n = 128
        gen = torch.Generator().manual_seed(11)
        chol = torch.linalg.cholesky(single_repetition_covariance().to(torch.complex128))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing="ij")
        centres = [(-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6), (0.6, 0.6)]
        sens = torch.stack([torch.exp(-((xx - a) ** 2 + (yy - b) ** 2)) for a, b in centres])
        sens = sens * torch.exp(1j * torch.stack([k * xx for k in range(4)]))
        sens = (sens / sens.abs().pow(2).sum(0, keepdim=True).sqrt()).to(torch.complex128)
        disk = ((xx**2 + yy**2) < 0.5).double() * 30.0
        shape = (2, 4, n, n)
        white = (
            torch.complex(
                torch.randn(shape, generator=gen, dtype=torch.float64),
                torch.randn(shape, generator=gen, dtype=torch.float64),
            )
            / 2**0.5
        )
        k = fft2c(sens * disk + torch.einsum("ij,bjhw->bihw", chol, white))
        k[..., n - 31 :] = 0
        _, lam, meta = estimate_group_maps_with_eigenvalue(
            [k.to(torch.complex64)], dict(DEFAULT_CALIBRATION)
        )
        assert (lam[:, (xx**2 + yy**2) < 0.3] > 0.95).all(), "disk lost support -- vacuous"
        assert meta["map_hole_fraction"] == [0.0, 0.0]

    def test_a_shape_mismatch_raises(self, estimated) -> None:
        _, lam, _ = estimated
        with pytest.raises(ValueError, match="does not match"):
            map_hole_fraction(lam[:, :-1], _reps(1)[0], 0.95)


class TestTheStore:
    def _expect(self) -> dict:
        return {"calibration": dict(DEFAULT_CALIBRATION), "recipe": DEFAULT_RECIPE}

    def test_round_trip_with_the_map(self, tmp_path, estimated) -> None:
        maps, lam, meta = estimated
        path = save_coil_maps_with_eigenvalue(tmp_path / "g.pt", maps, lam, meta)
        assert torch.equal(load_leading_eigenvalue(path, **self._expect()), lam)
        assert torch.equal(load_leading_eigenvalue(path, slice_index=1, **self._expect()), lam[1:2])
        loaded, _ = load_coil_maps(path, expect_shape=maps.shape, **self._expect())
        assert torch.equal(loaded, maps)

    @pytest.mark.parametrize(
        ("override", "recipe", "match"),
        [
            ({"eigen_threshold": 0.9}, DEFAULT_RECIPE, "eigen_threshold"),
            ({"acs_size": 20}, DEFAULT_RECIPE, "acs_size"),
            ({}, "input_repetition", "recipe"),
        ],
    )
    def test_another_calibration_or_recipe_is_refused(
        self, tmp_path, estimated, override, recipe, match
    ) -> None:
        """lambda_1 is read against eigen_threshold; a foreign store must not be served."""
        maps, lam, meta = estimated
        path = save_coil_maps_with_eigenvalue(tmp_path / "g.pt", maps, lam, meta)
        with pytest.raises(CoilMapMismatchError, match=match):
            load_leading_eigenvalue(
                path, calibration={**DEFAULT_CALIBRATION, **override}, recipe=recipe
            )

    def test_an_old_file_reads_as_absent(self, tmp_path) -> None:
        maps, meta = estimate_group_maps(_reps(), dict(DEFAULT_CALIBRATION))
        path = save_coil_maps(tmp_path / "old.pt", maps, meta)
        assert load_leading_eigenvalue(path, **self._expect()) is None
        loaded, _ = load_coil_maps(path, expect_shape=maps.shape, **self._expect())
        assert torch.equal(loaded, maps)

    def test_a_flag_without_the_tensor_raises(self, tmp_path, estimated) -> None:
        maps, _, meta = estimated
        with pytest.raises(ValueError, match="lacks"):
            save_coil_maps(tmp_path / "g.pt", maps, meta)
        torch.save({"maps": maps, "meta": meta}, tmp_path / "planted.pt")
        with pytest.raises(ValueError, match="lacks"):
            load_leading_eigenvalue(tmp_path / "planted.pt", **self._expect())

    def test_a_tensor_without_the_flag_raises(self, tmp_path, estimated) -> None:
        maps, lam, _ = estimated
        bare_meta = estimate_group_maps(_reps(), dict(DEFAULT_CALIBRATION))[1]
        with pytest.raises(ValueError, match="carries"):
            save_coil_maps_with_eigenvalue(tmp_path / "g.pt", maps, lam, bare_meta)
        torch.save({"maps": maps, "meta": bare_meta, EIGENVALUE_KEY: lam}, tmp_path / "p.pt")
        with pytest.raises(ValueError, match="carries"):
            load_leading_eigenvalue(tmp_path / "p.pt", **self._expect())

    def test_a_wrong_shape_raises(self, tmp_path, estimated) -> None:
        maps, lam, meta = estimated
        with pytest.raises(ValueError, match=r"\(S, H, W\)"):
            save_coil_maps_with_eigenvalue(tmp_path / "g.pt", maps, lam[:, :-1], meta)


class TestTheQualityCsv:
    def test_a_mixed_store_round_trips_from_meta(self, tmp_path, estimated) -> None:
        """One file with lambda_1 (one slice bodiless), one written before it existed."""
        maps, lam, meta = estimated
        new_meta = {**meta, "file_id": "2022061001_T1", "map_hole_fraction": [0.25, None]}
        save_coil_maps_with_eigenvalue(tmp_path / "2022061001_T1.pt", maps, lam, new_meta)
        old_maps, old_meta = estimate_group_maps(_reps(), dict(DEFAULT_CALIBRATION))
        save_coil_maps(tmp_path / "2022061002_T2.pt", old_maps, old_meta)

        path = write_quality_csv(tmp_path)
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            assert tuple(reader.fieldnames or ()) == QUALITY_COLUMNS
            rows = list(reader)
        assert path.name == "map_quality.csv"
        assert [(r["file"], r["slice"]) for r in rows] == [
            ("2022061001_T1.pt", "0"),
            ("2022061001_T1.pt", "1"),
            ("2022061002_T2.pt", "0"),
            ("2022061002_T2.pt", "1"),
        ]
        new, bodiless, old = rows[0], rows[1], rows[2]
        assert (new["patient"], new["contrast"]) == ("2022061001", "T1")
        assert (old["patient"], old["contrast"]) == ("2022061002", "T2")
        assert new["has_leading_eigenvalue"] == "true" and float(new["map_hole_fraction"]) == 0.25
        assert bodiless["map_hole_fraction"] == ""
        assert old["has_leading_eigenvalue"] == "false" and old["map_hole_fraction"] == ""
        for row in (new, old):
            assert float(row["eigen_threshold"]) == DEFAULT_CALIBRATION["eigen_threshold"]
            assert int(row["acs_size"]) == DEFAULT_CALIBRATION["acs_size"]
            assert row["recipe"] == DEFAULT_RECIPE

    def test_a_fraction_count_that_disagrees_with_the_slices_raises(
        self, tmp_path, estimated
    ) -> None:
        maps, lam, meta = estimated
        broken = {**meta, "map_hole_fraction": [0.0]}
        save_coil_maps_with_eigenvalue(tmp_path / "2022061001_T1.pt", maps, lam, broken)
        with pytest.raises(ValueError, match="1 hole fractions for 2 slices"):
            write_quality_csv(tmp_path)
