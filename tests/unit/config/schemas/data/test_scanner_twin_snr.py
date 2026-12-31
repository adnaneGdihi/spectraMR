"""The noise level of a scanner, given or named."""

import pytest

pytest.importorskip("spectramr_io.snr_presets", reason="needs a spectramr_io with it")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from tests.unit.config.schemas.data._twin_configs import one_scanner_config

NAMED = {"snr0": {}, "snr_preset": "halbach_47mt_head"}


@pytest.mark.parametrize(
    ("scanner", "message"),
    [
        ({"snr0": {}}, "needs snr0 per anatomy or the name"),
        ({"snr0": {"brain": 0.0}}, "must be positive"),
        ({"snr_preset": "halbach_47mt_head"}, "stands for snr0"),
        (NAMED | {"snr0_field_t": 1.5}, "stands for snr0"),
        (NAMED | {"snr_preset": "none"}, "snr_preset: unknown preset"),
    ],
)
def test_one_noise_level_is_declared(scanner, message):
    with pytest.raises(ValueError, match=message):
        one_scanner_config(scanner)


def test_the_name_gives_the_values_of_the_library():
    from spectramr_io.snr_presets import SNR_PRESETS

    want, preset = SNR_PRESETS["halbach_47mt_head"], one_scanner_config(NAMED).scanners["a"]
    assert (preset.snr0["brain"], preset.snr0_field_t) == (want.snr0, want.field_t)
    assert preset.snr_preset == "halbach_47mt_head"


def test_a_dump_of_a_named_level_loads_again():
    config = one_scanner_config(NAMED)
    for dump in (config.model_dump(mode="json"), config.model_dump()):
        assert ScannerTwinConfigSchema.model_validate(dump) == config
