"""What the mapping strategy does with sessions that hold different contrasts."""

from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.data.scanner_twin_contrast_sets import (
    ScannerTwinContrastSetsSchema,
)
from spectramr.infrastructure.physics.signal_models.spin_echo_maps import (
    fit_spin_echo_maps,
    spin_echo_signal,
)
from spectramr.infrastructure.training.strategies.multi_param_acquisition import draw_present
from spectramr.infrastructure.training.strategies.multi_param_contrast_sets import (
    check_contrast_sets,
    contrast_present,
)


def _cfg(**extra):
    return SimpleNamespace(bloch_consistency_lambda=extra.pop("bloch", 0.0), **extra)


def _data(sets=True):
    return SimpleNamespace(
        scanner_twin=SimpleNamespace(
            contrast_sets=ScannerTwinContrastSetsSchema(count=(1, 2)) if sets else None
        )
    )


def test_a_network_without_present_is_refused_by_name():
    with pytest.raises(ValueError, match="takes no 'present'"):
        check_contrast_sets(SimpleNamespace(), _cfg(), _data())
    check_contrast_sets(SimpleNamespace(), _cfg(), _data(sets=False))
    check_contrast_sets(SimpleNamespace(reads_presence=True), _cfg(), _data())
    with pytest.raises(ValueError, match="bloch_consistency_lambda"):
        check_contrast_sets(SimpleNamespace(reads_presence=True), _cfg(bloch=1.0), _data())


def test_presence_is_read_from_the_batch():
    assert contrast_present({}, torch.device("cpu")) is None
    value = contrast_present({"contrast_present": torch.tensor([[1.0, 0.0]])}, torch.device("cpu"))
    assert value is not None and value.tolist() == [[1.0, 0.0]]


def test_dropout_keeps_at_least_one_of_the_held_contrasts():
    torch.manual_seed(0)
    held = torch.tensor([[0.0, 1.0, 0.0, 1.0]]).repeat(500, 1)
    kept = draw_present(500, 4, 0.9, torch.device("cpu"), held)
    assert bool((kept.sum(1) >= 1).all()) and not bool(((held == 0) & (kept == 1)).any())
    assert set(kept.sum(0).nonzero().flatten().tolist()) == {1, 3}


def test_the_classical_fit_of_an_item_reads_its_own_contrasts():
    protocols = [
        (500.0, 15.0, 0.0),
        (4000.0, 15.0, 0.0),
        (4000.0, 90.0, 0.0),
        (4000.0, 90.0, 1000.0),
    ]
    maps = [torch.full((2, 1, 4, 4), v) for v in (900.0, 80.0, 1.0, 1e-3)]
    images = spin_echo_signal(*maps, protocols)
    images[0, 3] = 0.0  # the first item holds no diffusion-weighted scan
    present = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    fit = fit_spin_echo_maps(images, protocols, present=present)
    alone = fit_spin_echo_maps(images[1:], protocols)
    for name, value in alone.items():
        torch.testing.assert_close(fit[name][1:], value, rtol=1e-4, atol=1e-6)
    assert not fit["adc"][0].any()
    assert float(fit["t1_ms"][0].mean()) == pytest.approx(900.0, rel=0.05)
