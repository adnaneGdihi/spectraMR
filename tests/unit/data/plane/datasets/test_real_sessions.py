import json

import pytest
import torch

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.core.scan_faults import FAULT_NAMES
from spectramr.core.seeding import SeedPlan
from spectramr.data.index.real_sessions import sessions_from_manifest
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets.real_sessions import TRUTH_KEYS, RealSessionDataset
from spectramr.infrastructure.physics.fft_ops import ifft2c
from tests.unit.data._real_sessions import sessions_config, write_people


def _dataset(tmp_path, **kwargs):
    manifest = write_people(tmp_path, **kwargs)
    config = sessions_config(manifest)
    return RealSessionDataset(sessions_from_manifest(str(manifest), ["T1", "FLAIR"]), config)


def test_item_shapes_flags_and_column_lines(tmp_path):
    data = _dataset(tmp_path)
    assert len(data) == 4
    item = data[3]
    assert item["subject_id"] == "1" and item["file_id"] == "1-slice01"
    assert item["input"].shape == item["target"].shape == (2, 32, 32)
    assert item["contrast_kspace"].shape == (2, 4, 32, 32)
    mask = item["contrast_mask"]
    assert torch.equal(mask, mask[:, :1].expand_as(mask))  # whole columns
    assert not mask[:, :, :4].any() and not mask[:, :, 28:].any()  # never a zero-padded one
    assert not item["contrast_kspace"][:, :, :, mask[0, 0] == 0].any()
    assert item["has_reference_contrasts"] and item["free_contrast_gain"]
    assert not any(item[f"has_{name}"] for name in TRUTH_KEYS)
    assert not any(name in item for name in TRUTH_KEYS)
    assert item["contrast_shift_px"].shape == (1, 2)
    assert json.loads(item["value_sources"])["T1"]["tr_ms"] == "header"
    assert [row["TI_ms"] for row in item["acquisition_params"]] == [0.0, 1655.0]
    assert item["acquisition_vector"].shape == (2, 12)
    assert (item["acquisition_vector"][:, 10] > 0).all()


def test_undersampling_is_the_share_of_the_acquired_matrix(tmp_path):
    item = _dataset(tmp_path)[0]
    # 24 of the 32 columns were acquired; the zero padding is not a fault.
    share = 1.0 - item["contrast_mask"][:, 0].sum(1) / 24
    at = FAULT_NAMES.index("undersampling")
    torch.testing.assert_close(item["fault_strength"][:, at], share)


def test_the_contrasts_share_one_scale_and_the_reference_is_another_repetition(tmp_path):
    data = _dataset(tmp_path)
    item = data[0]
    peaks = item["observed_contrasts"].amax(dim=(1, 2))
    assert item["scale"].shape == () and peaks.amax().item() == pytest.approx(2 / 3)
    assert peaks[0] > 1.5 * peaks[1]  # the T1 head is twice as bright, and stays so
    maps = item["sensitivity_complex"]
    zero_filled = (maps.conj() * ifft2c(item["contrast_kspace"][0])).sum(0).abs()
    torch.testing.assert_close(zero_filled, item["observed_contrasts"][0])
    assert not torch.allclose(item["reference_contrasts"][0], item["observed_contrasts"][0])
    records = data.split_records()
    assert {r["subject_id"] for r in records} == {"0", "1"} and len(records) == 8


def test_one_repetition_gives_no_reference(tmp_path):
    item = _dataset(tmp_path, reps=1)[0]
    assert "contrast_shift_px" not in item
    assert not item["has_reference_contrasts"] and not item["reference_contrasts"].any()


def test_slices_outside_the_volume_are_refused(tmp_path):
    manifest = write_people(tmp_path)
    people = sessions_from_manifest(str(manifest), ["T1", "FLAIR"])
    with pytest.raises(ValueError, match="volume of 2"):
        RealSessionDataset([people[0]._replace(slices=[2])], sessions_config(manifest))


def test_matching_protocols_give_one_acquisition_vector(tmp_path):
    """Every column a network could tell the sides apart by, except the noise and the spoiler b."""
    pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")
    config = {
        "matrix": 32, "item": "session", "field_t": 0.3, "fov_mm": {"brain": 240.0},
        "phase_encode_axis": -1, "patients": ["brain/healthy"], "n_coils": 2,
        "protocols": {
            "t1w": {"tr_ms": 500, "te_ms": 18.4, "acquired_lines": 24},
            "flair": {"family": "inversion_recovery", "tr_ms": 7500, "te_ms": 98, "ti_ms": 1655},
        },
        "protocol_of": {"brain": ["t1w", "flair"]},
        "scanners": {"a": {"snr0": {"brain": 60.0}, "acceleration": 2.0, "coils": {"map_phase": "first_coil"}}},
    }  # fmt: skip
    twin = TwinScanner(ScannerTwinConfigSchema.model_validate(config), serves_kspace=False)
    sim = twin.build(
        "session", preset="a", patient_class="brain/healthy", patient_seed=3, item_seed=5,
        coil_seed=1,
    )  # fmt: skip
    real = _dataset(tmp_path)[0]
    same = [0, 1, 2, 3, 5, 6, 7, 8, 9, 11]  # not b (4) or noise (10)
    torch.testing.assert_close(
        sim["acquisition_vector"][:, same], real["acquisition_vector"][:, same]
    )
    assert [r["FA_deg"] for r in real["acquisition_params"]] == [90.0, 90.0]
    assert json.loads(real["value_sources"])["T1"]["flip_deg"] == "declared"
    assert sim["scale"].shape == real["scale"].shape == ()
    columns = sim["contrast_mask"][0].amax(0)
    assert not columns[:4].any() and not columns[28:].any() and columns.any()
    # No signal and no noise outside the object of the measured side.
    assert not real["observed_contrasts"][:, 0, 0].any()


def test_a_simulated_session_takes_the_measured_scan_options(tmp_path):
    """One set of estimated maps, a target with noise of its own, and the head moved."""
    pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

    def build(**extra):
        row = {"tr_ms": 500, "te_ms": 18.4, "acquired_lines": 48}
        config = {
            "matrix": 64, "item": "session", "field_t": 0.3, "fov_mm": {"brain": 240.0},
            "phase_encode_axis": -1, "patients": ["brain/healthy"], "n_coils": 2,
            "protocols": {"t1w": row | extra.get("protocol", {}),
                          "t2w": {"tr_ms": 5500, "te_ms": 128, "echo_shift": -2.0}},
            "protocol_of": {"brain": ["t1w", "t2w"]},
            "scanners": {"a": {"snr0": {"brain": 9.0}, "acceleration": 2.0, "center_fraction": 0.27,
                               "coils": {"map_phase": "first_coil", "maps": "espirit",
                                         "maps_acs_lines": 16}} | extra.get("scanner", {})},
        }  # fmt: skip
        twin = TwinScanner(ScannerTwinConfigSchema.model_validate(config), serves_kspace=False)
        return twin.build(
            "session", preset="a", patient_class="brain/healthy", patient_seed=3, item_seed=5,
            coil_seed=1,
        )  # fmt: skip

    plain = build()
    maps = plain["sensitivity_complex"]
    noisy = build(protocol={"target_averages": 1})
    torch.testing.assert_close(noisy["observed_contrasts"], plain["observed_contrasts"])
    assert not torch.allclose(noisy["reference_contrasts"][0], plain["reference_contrasts"][0])
    torch.testing.assert_close(noisy["reference_contrasts"][1], plain["reference_contrasts"][1])
    back = (maps.conj() * ifft2c(plain["contrast_kspace"][1])).sum(0).abs()
    torch.testing.assert_close(back, plain["observed_contrasts"][1])  # T2w through T1w's maps
    moved = build(scanner={"head_offset_mm": {"y": (22.5, 22.5)}})
    torch.testing.assert_close(moved["t1_ms"], plain["t1_ms"].roll(6, dims=-2))


def test_a_random_pattern_is_drawn_per_pass_and_contrast_in_training_alone(tmp_path):
    config = sessions_config(write_people(tmp_path), line_pattern="random", center_fraction=0.1)
    people = sessions_from_manifest(config.manifest, ["T1", "FLAIR"])
    fixed = RealSessionDataset(people, config)
    trained = RealSessionDataset(people, config, SeedPlan(master=3))

    def masks(dataset, number):
        dataset.set_pass(number)
        return dataset[0]["contrast_mask"]

    assert torch.equal(masks(fixed, 0), masks(fixed, 1))
    first = masks(trained, 0)
    assert torch.equal(first, masks(trained, 0))
    assert not torch.equal(first, masks(trained, 1))
    assert not torch.equal(first[0], first[1])
