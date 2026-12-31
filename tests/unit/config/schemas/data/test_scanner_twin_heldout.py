"""``data.scanner_twin.heldout_scanners``: what it refuses and the two views of the config."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_heldout import reported_config, trained_config


def _twin(held, names="abc"):
    return ScannerTwinConfigSchema(
        patients=["brain/healthy"], protocol_of={"brain": ["t1w"]},
        protocols={"t1w": {"tr_ms": 500, "te_ms": 15}},
        scanners={n: {"snr0": {"brain": 100.0}} for n in names}, heldout_scanners=held,
    )  # fmt: skip


@pytest.mark.parametrize(
    "held, match",
    [
        (["d"], r"names \['d'\], which scanners does not configure"),
        (["a", "a"], "repeats a scanner"),
        (["c", "a", "b"], "holds out every scanner"),
    ],
)
def test_refused(held, match):
    with pytest.raises(ValueError, match=match):
        _twin(held)


def test_training_never_sees_the_name_and_reports_put_it_last():
    twin = _twin(["a"])
    assert list(trained_config(twin).scanners) == ["b", "c"]
    assert list(reported_config(twin).scanners) == ["b", "c", "a"]
    assert trained_config(twin) == _twin([], "bc")


def test_without_one_the_config_is_itself():
    twin = _twin([])
    assert trained_config(twin) is twin and reported_config(twin) is twin
