"""Which configurations declare the percentile-scale contract, and the corpus it leaves alone (#2241).

The corpus half is the characterization the change rests on: every
``experiments/inprogress`` arm that declares ``data.processing.data_range``
resolves to exactly that value with the contract in play, and the arms whose
declaration is the #2241 workaround resolve the same value without it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from spectramr.config.settings import TrainingSettings
from spectramr.core.metrics.computer import create_validation_metrics_computer
from spectramr.core.metrics.data_range_contract import DataRangeContractError
from spectramr.core.metrics.evaluation_metrics import resolve_image_data_range
from spectramr.core.metrics.outcome import MetricNotApplicableError
from spectramr.infrastructure.training.utils.metric_data_range import (
    SLICE_DATA_RANGE_KWARG,
    physical_unit_data_range,
    physical_unit_slice_data_range,
    physical_unit_slice_range_kwargs,
    scale_contract_from_config,
)
from tests.utils.corpus import tracked_yamls

_INPROGRESS = Path(__file__).resolve().parents[5] / "experiments" / "inprogress"


def _declared_range(path: Path) -> float | None:
    """``data.processing.data_range`` as the YAML spells it, without loading the arm."""
    raw = yaml.safe_load(path.read_text()) or {}
    processing = ((raw.get("data") or {}).get("processing")) or {}
    value = processing.get("data_range") if isinstance(processing, dict) else None
    return float(value) if isinstance(value, int | float) else None


_DECLARED = sorted(
    (p for p in tracked_yamls(_INPROGRESS) if _declared_range(p) is not None),
    key=str,
)


def _p99_image(peak: float = 2.05, scale: float = 1.0) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 64), torch.linspace(-1, 1, 64), indexing="ij")
    image = ((xx**2 + yy**2) < 0.6).float()
    image[20:23, 30:33] = peak
    return (image * scale).expand(2, 1, 64, 64).clone()


def test_the_corpus_census_still_finds_the_declared_arms() -> None:
    """54 on 2026-10-04 (33 at 2.0, 21 at 1.0); fewer means the YAML read went blind."""
    assert len(_DECLARED) >= 54, len(_DECLARED)


@pytest.mark.parametrize("arm", _DECLARED, ids=lambda p: str(p.relative_to(_INPROGRESS)))
def test_a_declared_range_resolves_unchanged(arm: Path) -> None:
    config = TrainingSettings.from_yaml(str(arm))
    declared = _declared_range(arm)
    assert config.data.processing.data_range == declared
    contract = scale_contract_from_config(config)
    for target in (_p99_image(peak=1.5), _p99_image(), _p99_image(scale=2400.0)):
        got = resolve_image_data_range(target, declared, metric_name="psnr", contract=contract)
        assert got == declared

    if contract is None:
        return
    # The workaround arms: the contract alone gives what the declaration gives,
    # on the very batch that made the sign test report NaN.
    assert declared == 1.0
    with pytest.raises(MetricNotApplicableError):
        resolve_image_data_range(_p99_image(), None, metric_name="psnr")
    assert (
        resolve_image_data_range(_p99_image(), None, metric_name="psnr", contract=contract) == 1.0
    )


class TestWhichConfigurationsDeclareIt:
    # Not an r2r arm: those refuse enable_log_scaling at load, one of the cases below.
    _ARM = _INPROGRESS / "self_supervised" / "ei_unet_m4raw_r4.yaml"

    def _with(self, tmp_path: Path, **processing: object) -> TrainingSettings:
        raw = yaml.safe_load(self._ARM.read_text())
        raw["data"]["processing"].pop("data_range")
        # The arm itself now scales on its ACS lines; the cases start from the image quantile.
        raw["data"]["processing"].update(kspace_scale_domain="image", kspace_scale_reference="target")
        raw["data"]["processing"].update(processing)
        path = tmp_path / "arm.yaml"
        path.write_text(yaml.safe_dump(raw))
        return TrainingSettings.from_yaml(str(path))

    def test_the_m4raw_preset_image_scale_declares_it(self, tmp_path: Path) -> None:
        contract = scale_contract_from_config(self._with(tmp_path))
        assert contract is not None and contract.quantile == 0.99
        assert "kspace_scale_domain=image" in contract.describe()

    @pytest.mark.parametrize(
        "processing",
        [
            {"enable_kspace_normalization": False},
            {"kspace_scale_domain": "kspace"},
            {"enable_log_scaling": True},
            {"kspace_percentile": 1.0},
            {"kspace_scale_domain": "acs"},
            {"kspace_scale_domain": "acs_window"},
        ],
        ids=["off", "kspace-domain", "log-compressed", "max-normalized", "acs", "acs-window"],
    )
    def test_these_do_not(self, tmp_path: Path, processing: dict) -> None:
        assert scale_contract_from_config(self._with(tmp_path, **processing)) is None

    def test_a_kspace_domain_scale_keeps_the_sign_test(self, tmp_path: Path) -> None:
        """The scope: a k-space quantile says nothing about the image peak, so N/A stays."""
        contract = scale_contract_from_config(self._with(tmp_path, kspace_scale_domain="kspace"))
        with pytest.raises(MetricNotApplicableError):
            resolve_image_data_range(_p99_image(), None, metric_name="psnr", contract=contract)

    def test_an_unapplied_scale_under_the_declaration_raises(self, tmp_path: Path) -> None:
        contract = scale_contract_from_config(self._with(tmp_path))
        with pytest.raises(DataRangeContractError):
            resolve_image_data_range(
                _p99_image(scale=2400.0), None, metric_name="psnr", contract=contract
            )

    def test_the_physical_unit_range_scores_a_linear_kspace_pair_under_its_contract(
        self, tmp_path: Path
    ) -> None:
        """experiment_11_linear_kspace died at step 1: a de-normalised peak of ~143 vs 20."""
        contract = scale_contract_from_config(self._with(tmp_path))
        assert contract is not None
        computer = create_validation_metrics_computer(
            ["psnr", "ssim", "clinical_ssim"], scale_contract=contract
        )
        target = _p99_image(scale=143.0 / 2.05)
        pred = target + 0.5 * torch.randn_like(target)
        with pytest.raises(DataRangeContractError):
            computer.compute(pred, target)
        out = computer.compute(pred, target, data_range=physical_unit_data_range(target))
        assert all(torch.isfinite(torch.tensor(v)) for v in out.values()), out

    def test_no_data_block_declares_nothing(self) -> None:
        assert scale_contract_from_config(object()) is None


def _inline_validation_range(target_transformed: torch.Tensor) -> float:
    """The arithmetic cohort validation inlined before it called the owner."""
    with torch.no_grad():
        _peak = target_transformed.abs().max()
        return torch.where(_peak > 1e-6, _peak, torch.ones_like(_peak)).item()


@pytest.mark.parametrize(
    "target",
    [
        torch.randn(3, 1, 16, 16) * 150,
        torch.randn(2, 4, 8, 8, dtype=torch.complex64) * 40,
        torch.zeros(2, 1, 8, 8),
        torch.full((2, 1, 8, 8), 5e-7),
        torch.full((2, 1, 8, 8), -2e-6),
    ],
    ids=["real", "complex", "zeros", "below-floor", "negative-above-floor"],
)
def test_the_owner_is_bit_identical_to_the_inline_validation_rule(target: torch.Tensor) -> None:
    got = physical_unit_data_range(target)
    assert got.dim() == 0 and got.device == target.device
    assert got.item() == _inline_validation_range(target)


def test_the_owner_stays_on_the_input_device_with_no_host_transfer() -> None:
    got = physical_unit_data_range(torch.empty(2, 1, 8, 8, device="meta"))
    assert got.device.type == "meta" and got.dim() == 0


def test_the_slice_range_is_each_samples_peak_with_the_same_floor() -> None:
    target = torch.stack([torch.full((1, 8, 8), 3.0), torch.full((1, 8, 8), 5e-7)])
    target[0, 0, 0, 0] = -7.0
    got = physical_unit_slice_data_range(target)
    assert got.tolist() == [7.0, 1.0]
    assert physical_unit_slice_range_kwargs(target)[SLICE_DATA_RANGE_KWARG].shape == (2,)
    assert physical_unit_slice_data_range(torch.empty(2, 1, 8, 8, device="meta")).device.type == "meta"


def _phantom(level: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 48), torch.linspace(-1, 1, 48), indexing="ij")
    target = level * ((yy / 0.8) ** 2 + (xx / 0.6) ** 2 < 1).float() * (0.6 + 0.4 * torch.rand(48, 48, generator=g))
    return (target + 0.05 * level * torch.randn(48, 48, generator=g))[None, None], target[None, None]


def test_physical_unit_clinical_ssim_at_batch_two_equals_batch_one() -> None:
    """Validation (batch 2) and the test pass (batch 1) score a slice alike; psnr/ssim keep the batch range."""
    computer = create_validation_metrics_computer(["psnr", "ssim", "clinical_ssim"])
    p_dim, t_dim = _phantom(0.5, 0)
    p_bright, t_bright = _phantom(1.0, 1)
    pred, target = torch.cat([p_dim, p_bright]), torch.cat([t_dim, t_bright])

    def score(p: torch.Tensor, t: torch.Tensor, slices: bool) -> dict[str, float]:
        extra = physical_unit_slice_range_kwargs(t) if slices else {}
        return computer.compute(p, t, data_range=physical_unit_data_range(t).item(), **extra)

    batch = score(pred, target, True)
    alone = [score(p_dim, t_dim, True), score(p_bright, t_bright, True)]
    assert batch["clinical_ssim"] == pytest.approx(
        (alone[0]["clinical_ssim"] + alone[1]["clinical_ssim"]) / 2, abs=1e-6
    )
    # The batch-peak range is unchanged for every other metric.
    assert score(pred, target, False)["psnr"] == batch["psnr"]
    assert score(pred, target, False)["ssim"] == batch["ssim"]
    # PLANTED: without the slice range the dim slice is graded on its batch-mate's peak.
    pooled = score(pred, target, False)["clinical_ssim"]
    assert pooled != pytest.approx(batch["clinical_ssim"], abs=1e-3)
