"""The Stage A residual seam: artifact loading, the per-batch draw and its reachability."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from spectramr.core.metrics.nr_consistency import _as_complex_image
from spectramr.infrastructure.calibration.residual_calibration import calibration_path
from spectramr.infrastructure.training.strategies import residual_ensemble_seam as rs

from . import _residual_fixtures as fx


def test_members_are_mu_plus_a_residual_on_the_free_bins_only(tmp_path: Path) -> None:
    data = fx.batch()
    rung = fx.draw(fx.seam(tmp_path), data)
    members = torch.stack([_as_complex_image(m) for m in rung.members])
    residual = members - data["mu"].unsqueeze(0)
    assert rung.members.shape == (4, fx.BATCH, 2 * fx.COILS, fx.SIZE, fx.SIZE)
    assert not torch.is_complex(rung.members)
    off = ~rung.free.expand_as(residual[0])
    assert residual[:, off].abs().max() == 0
    assert residual[:, rung.free.expand_as(residual[0])].abs().mean() > 0
    # The data-gated support only widens free by the cells calibration closed.
    assert not (rung.free & ~rung.gate_free).any()
    # Measured bins never move: the free support excludes them.
    assert not (rung.free & (data["mask"] > 0)).any()


def test_the_std_is_the_analytic_scale_on_the_free_bins(tmp_path: Path) -> None:
    """kappa = 1 everywhere: the std is sigma_s on the free bins and exactly 0 elsewhere."""
    rung = fx.draw(fx.seam(tmp_path), fx.batch())
    assert torch.allclose(rung.std[rung.free], torch.full_like(rung.std[rung.free], fx.SIGMA))
    assert rung.std[~rung.free].abs().max() == 0


def test_members_are_reproducible_and_distinct(tmp_path: Path) -> None:
    the_seam, data = fx.seam(tmp_path), fx.batch()
    first, second = fx.draw(the_seam, data), fx.draw(the_seam, data)
    assert torch.equal(first.members, second.members)
    assert not torch.equal(first.members[0], first.members[1])


def test_the_noise_stream_is_never_a_member_stream(tmp_path: Path) -> None:
    """PLANTED: the energy score's noise on a member's generator would share its stream."""
    rung = fx.draw(fx.seam(tmp_path), fx.batch())
    block = rs.STREAM_STRIDE
    members = {fx.SEED + block + i for i in range(4)}
    assert rung.noise_generator.initial_seed() == fx.SEED + block + rs.NOISE_STREAM_OFFSET
    assert rung.noise_generator.initial_seed() not in members


def test_no_residual_stream_is_the_samplers_own_stream() -> None:
    """PLANTED: block 0 at offset 0 replayed the reverse loop's eps (sampler offset 0) in member 0.

    The sampler and its C6 members own offsets below one stride; every residual block is above.
    """
    blocks = [rs.stream_block(b, r, 2, k, 2) for b in range(3) for r in range(2) for k in range(2)]
    offsets = {o for blk in blocks for o in (*range(blk, blk + 4), blk + rs.NOISE_STREAM_OFFSET)}
    assert min(offsets) >= rs.STREAM_STRIDE > 4


def _residual(rung: rs.ResidualRung, data: dict) -> torch.Tensor:
    return torch.stack([_as_complex_image(m) for m in rung.members]) - data["mu"].unsqueeze(0)


def test_batches_rungs_and_ranks_draw_independent_residuals(tmp_path: Path) -> None:
    """PLANTED: a generator rebuilt from the bare seed replays one eps in every batch and rung."""
    the_seam, data = fx.seam(tmp_path, accelerations=(fx.ACCEL, 4.0)), fx.batch()
    base = fx.draw(the_seam, data)
    others = [
        fx.draw(the_seam, data, batch_index=1),
        fx.draw(the_seam, data, accel=4.0),
        fx.draw(the_seam, data, rank=1, world_size=2),
    ]
    free = base.free.expand_as(_residual(base, data)[0])
    for other in others:
        assert torch.equal(other.free, base.free)
        assert not torch.equal(_residual(other, data)[:, free], _residual(base, data)[:, free])
        assert other.noise_generator.initial_seed() != base.noise_generator.initial_seed()
    again = fx.draw(the_seam, data, batch_index=1)
    assert torch.equal(again.members, others[0].members)
    assert torch.equal(again.noise_generator.get_state(), others[0].noise_generator.get_state())


def test_stream_blocks_never_overlap_and_refuse_an_unknown_rung(tmp_path: Path) -> None:
    blocks = {rs.stream_block(b, r, 3, k, 2) for b in range(4) for r in range(3) for k in range(2)}
    assert len(blocks) == 24 and min(blocks) == rs.STREAM_STRIDE
    assert rs.STREAM_STRIDE > rs.NOISE_STREAM_OFFSET + 4
    with pytest.raises(ValueError, match="stream_block"):
        rs.stream_block(0, 3, 3, 0, 1)
    with pytest.raises(ValueError, match="not one of the calibration"):
        fx.draw(fx.seam(tmp_path), fx.batch(), accel=3.0)


def test_the_noise_factor_is_sigma_times_the_noise_basis() -> None:
    sigma = torch.tensor([0.5, 2.0])
    factor = rs.noise_factor("whitened", sigma, 3)
    assert torch.equal(factor, sigma[:, None, None] * torch.eye(3, dtype=torch.complex64))
    with pytest.raises(ValueError, match="supplies no residual noise factor"):
        rs.noise_factor("estimate", sigma, 3)


def test_complex_mu_keeps_complex_members(tmp_path: Path) -> None:
    rung = fx.draw(fx.seam(tmp_path), fx.batch(), n=2, layout=lambda t: t)
    assert torch.is_complex(rung.members) and rung.members.shape == (
        2,
        fx.BATCH,
        fx.COILS,
        fx.SIZE,
        fx.SIZE,
    )


def test_a_missing_artifact_names_the_calibration_command(tmp_path: Path) -> None:
    cfg = fx.config()
    checkpoint, key = fx.artifact(tmp_path, cfg)
    calibration_path(checkpoint).unlink()
    with pytest.raises(FileNotFoundError, match="--calibrate-residual"):
        rs.ResidualEnsembleSeam(cfg, checkpoint, key)


def test_a_gate_tau_other_than_the_artifacts_is_refused(tmp_path: Path) -> None:
    checkpoint, _ = fx.artifact(tmp_path, fx.config())
    other = fx.config(gate_tau=2.0)
    key = rs.calibration_key_for(
        other, checkpoint, horizon=8, mask_family="equispaced", num_coils=fx.COILS,
        matrix_size=(fx.SIZE, fx.SIZE), accelerations=[fx.ACCEL],
    )  # fmt: skip
    with pytest.raises(ValueError, match="gate_tau"):
        rs.ResidualEnsembleSeam(other, checkpoint, key)


def test_auto_without_a_checkpoint_raises_and_a_path_is_read_as_declared(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="resumed from none"):
        rs.artifact_path(fx.config(), None)
    declared = fx.config(calibration=str(tmp_path / "k.json"))
    assert rs.artifact_path(declared, None) == tmp_path / "k.json"


def test_a_batch_off_the_artifact_geometry_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="coils/matrix"):
        fx.seam(tmp_path).check_batch(fx.COILS, (fx.SIZE, 2 * fx.SIZE))


def test_the_provider_reads_the_delivered_kappa(tmp_path: Path) -> None:
    """kappa (delivered), never kappa_joint: zero the delivered table and nothing is drawn."""
    cfg = fx.config()
    checkpoint, key = fx.artifact(tmp_path, cfg, kappa=0.0)
    rung = fx.draw(rs.ResidualEnsembleSeam(cfg, checkpoint, key), fx.batch())
    assert not rung.free.any() and rung.std.abs().max() == 0


def test_row_names_expand_volume_major() -> None:
    assert rs.row_names({"contrast": ["T1", "T2"]}, "contrast", 4) == ["T1", "T1", "T2", "T2"]
    with pytest.raises(ValueError, match="carries none"):
        rs.row_names({}, "contrast", 2)
    with pytest.raises(ValueError, match="cannot be spread"):
        rs.row_names({"contrast": ["T1", "T2"]}, "contrast", 3)


def test_contrasts_must_be_declared_for_the_key(tmp_path: Path) -> None:
    cfg = fx.config()
    cfg.data.pairing.contrasts = None
    with pytest.raises(ValueError, match=r"data\.pairing\.contrasts"):
        fx.artifact(tmp_path, cfg)


def test_reachable_from_a_cold_import_of_the_diffusion_strategy() -> None:
    """Registered is not reachable: import only the production strategy module."""
    code = (
        "import spectramr.infrastructure.training.strategies.diffusion as d;"
        "from spectramr.models.diffusion.residual_scales import RESIDUAL_SCALES;"
        "print('calibrated_gaussian' in RESIDUAL_SCALES, d.__file__)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()
    assert out[0] == "True"
    assert Path(out[1]).resolve().is_relative_to(Path(rs.__file__).resolve().parents[3])


@pytest.mark.parametrize(
    "first",
    [
        "spectramr.infrastructure.calibration.residual_calibration",
        "spectramr.infrastructure.calibration.residual_calibration_sums",
        "spectramr.infrastructure.training.strategies.residual_ensemble_seam",
    ],
)
def test_the_calibration_package_imports_first_in_a_cold_process(first: str) -> None:
    """PLANTED: a name import of residual_calibration here closes a cycle through kspace_process."""
    subprocess.run([sys.executable, "-c", f"import {first}"], check=True, capture_output=True)
