"""Before and after contrast agent as input and target of one simulated patient."""

import pytest
import torch

pytest.importorskip("spectramr_io.tissue_micro", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

SEEDS = {
    "patient_class": "brain/tumour", "preset": "nominal", "patient_seed": 7, "item_seed": 8,
    "coil_seed": 9,
}  # fmt: skip
T1W = {"tr_ms": 500, "te_ms": 15}


def _session(dose=0.1, **extra):
    config = ScannerTwinConfigSchema(
        item="session", matrix=64, patients=["brain/tumour"],
        protocols={
            "pdw": {"tr_ms": 4000, "te_ms": 15}, "before": T1W,
            "after": {**T1W, "contrast_minutes": 5, "contrast_dose_mmol_kg": dose},
        },
        protocol_of={"brain": ["after", "pdw", "before"]}, **extra,
    )  # fmt: skip
    return config, TwinScanner(config).build("session", **SEEDS)


def test_the_scan_after_the_bolus_is_the_target_and_the_others_the_input():
    _, pair = _session(target_protocol="after")
    _, every = _session()
    assert pair["input"].shape == (2, 64, 64) and pair["target"].shape == (1, 64, 64)
    # The same scans as without the option, up to the item's scale.
    ratio = every["scale"] / pair["scale"]
    torch.testing.assert_close(pair["input"], every["input"][1:] * ratio)
    torch.testing.assert_close(pair["target"], every["target"][:1] * ratio)
    torch.testing.assert_close(pair["reference_contrasts"], every["target"][1:] * ratio)
    assert pair["contrast_kspace"].shape[0] == pair["contrast_mask"].shape[0] == 2
    assert pair["acquisition_vector"].shape[0] == len(pair["acquisition_params"]) == 2
    assert pair["lesion_cnr"].shape == (1,)
    lesion = pair["lesion_mask"][0] > 0.5
    before, after = pair["reference_contrasts"][1], pair["target"][0]
    assert float(after[lesion].mean()) > 1.1 * float(before[lesion].mean())
    row = pair["target_acquisition_params"]
    assert row["minutes"] == 5 and row["contrast_dose_mmol_kg"] == 0.1
    assert 0 <= pair["b_values"] < 5


def test_nothing_of_the_target_reaches_the_input():
    _, low = _session(target_protocol="after")
    _, high = _session(dose=0.3, target_protocol="after")
    assert not torch.equal(low["target"], high["target"])
    served = set(low) - {"target", "target_acquisition_params", "lesion_cnr"}
    for key in served:
        if isinstance(low[key], torch.Tensor):
            assert torch.equal(low[key], high[key]), key
        else:
            assert low[key] == high[key], key


def test_without_the_option_a_session_is_what_it_was():
    _, item = _session()
    assert item["input"].shape == item["target"].shape == (3, 64, 64)
    assert torch.equal(item["target"], item["reference_contrasts"])
    assert "target_acquisition_params" not in item
    doses = [row.get("contrast_dose_mmol_kg") for row in item["acquisition_params"]]
    assert doses == [0.1, None, None]


def test_the_mapping_network_reads_its_extras_under_the_names_a_session_writes():
    """A misspelt key would read as its default, so no run would show it."""
    from spectramr.models.multi_param.acquisition_embedding import ACQUISITION_EXTRAS

    after = {**T1W, "contrast_minutes": 5, "contrast_dose_mmol_kg": 0.2, "averages": 4}
    config = ScannerTwinConfigSchema(
        item="session", matrix=64, patients=["brain/tumour"],
        protocols={"before": T1W, "after": after}, protocol_of={"brain": ["before", "after"]},
    )  # fmt: skip
    row = TwinScanner(config).build("session", **SEEDS)["acquisition_params"][1]
    got = {name: row[key] for name, (key, _, _) in ACQUISITION_EXTRAS.items()}
    assert got == {"nex": 4, "contrast_dose": 0.2, "contrast_minutes": 5}
