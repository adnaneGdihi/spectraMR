"""The ``scanner_twin`` route: patient sets, their planted leak, and what it refuses."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.core.condition_schedule import ScheduleBook
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.scanner_twin_route import (
    _require_a_contrast_that_shows_it,
    _visibility,
    scanner_twin_datasets,
)
from spectramr.data.plane.datasets.scanner_twin import ScannerTwinFixedDataset
from spectramr.data.splits.split_guard import SplitLeakError
from spectramr.infrastructure.physics.fft_ops import sense_adjoint


def _twin(**knobs):
    return ScannerTwinConfigSchema(
        matrix=32,
        patients=["brain/healthy", "brain/stroke/acute"],
        protocols={"t1w": {"tr_ms": 500, "te_ms": 15}},
        protocol_of={"brain": ["t1w"]},
        train_patients=3,
        probe_patients=1,
        heldout_patients=2,
        epoch_items=4,
        **knobs,
    )


def _data(twin=None, output="image"):
    from spectramr.config.schemas.data import DataConfigSchema

    data = DataConfigSchema(
        dataset_type="scanner_twin",
        domain={"output": output},
        processing={"enable_kspace_normalization": False, "enable_image_normalization": False},
    )
    return data.model_copy(update={"scanner_twin": twin or _twin()})


def _played_as(row, **kind):
    return ScannerTwinConfigSchema(
        matrix=32, patients=["heart/healthy"], protocols={"pc": row}, protocol_of={"heart": ["pc"]},
        train_patients=1, probe_patients=1, heldout_patients=1, epoch_items=1, **kind,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("timing", "why"), [({"te_ms": 1}, ".*te_ms 1"), ({"tr_ms": 4}, ".*tr_ms.*too short")]
)
def test_a_flow_scan_that_cannot_be_played_stops_the_load(timing, why):
    row = {"family": "phase_contrast", "tr_ms": 20, "te_ms": 6, "flip_deg": 20} | timing
    data = _data(_played_as(row, item="phase_contrast", phase_contrast={}), "kspace")
    coded = {"enabled": True, "venc": 1.5, "encoding_scheme": "four_point_reference"}
    data = type(data)(**{**data.model_dump(exclude_unset=True), "phase_contrast": coded})
    with pytest.raises(ValueError, match=rf"protocols\.pc: {why}"):
        scanner_twin_datasets(data, SeedPlan(master=7))


def test_a_file_that_is_no_sequence_stops_the_load(tmp_path):
    (tmp_path / "bad.seq").write_text("not a sequence")
    with pytest.raises(ValueError, match=r"protocols\.pc: "):
        scanner_twin_datasets(
            _data(_played_as({"file": str(tmp_path / "bad.seq")}), "kspace"), SeedPlan(master=7)
        )


def test_a_velocity_encoding_reaches_the_scan_and_the_digest():
    def sets(venc, scheme="four_point_reference"):
        from spectramr.config.schemas.data import DataConfigSchema

        protocol = {"family": "phase_contrast", "tr_ms": 20, "te_ms": 6, "flip_deg": 20}
        data = DataConfigSchema(
            dataset_type="scanner_twin",
            domain={"output": "kspace"},
            processing={"enable_kspace_normalization": False, "enable_image_normalization": False},
            phase_contrast={"enabled": True, "venc": venc, "encoding_scheme": scheme},
            scanner_twin={
                "item": "phase_contrast", "matrix": 32, "patients": ["heart/healthy"],
                "protocols": {"pc": protocol | {"min_amplitude": 0.05}},
                "protocol_of": {"heart": ["pc"]}, "scanners": {"a": {"snr0": {"heart": 6}}},
                "train_patients": 2, "probe_patients": 1, "heldout_patients": 1, "epoch_items": 2,
                "phase_contrast": {},
            },
        )  # fmt: skip
        return scanner_twin_datasets(data, SeedPlan(master=7))

    train, probe = sets(1.5)
    assert probe[0]["input"].shape == (4, 4, 1, 32, 32)
    assert probe[0]["venc"].tolist() == [1.5] * 3
    digests = {train.evaluation_digest, sets(2.0)[0].evaluation_digest,
               sets(1.5, "two_point")[0].evaluation_digest}  # fmt: skip
    assert len(digests) == 3 and sets(1.5)[0].evaluation_digest == train.evaluation_digest


def test_another_build_of_the_library_gives_another_digest(monkeypatch):
    """Two builds of one version may simulate other data, on which a saved run must not go on."""
    from spectramr.data.builders import scanner_twin_route as route

    def digest(build):
        monkeypatch.setattr(route, "extension_identity", lambda: build)
        return scanner_twin_datasets(_data(), SeedPlan(master=7))[0].evaluation_digest

    assert digest("a") == digest("a") != digest("b")


def _planner(epoch):
    return torch.tensor([[0, 0], [1, 2], [1, 0], [0, 1]]) + torch.tensor([0, 0 * epoch])


def _epoch(train, workers):
    train.bind_schedule(ScheduleBook(len(train), _planner))
    train.set_epoch(1)
    loader = torch.utils.data.DataLoader(train, batch_size=2, num_workers=workers)
    return list(loader)


def test_items_do_not_depend_on_the_worker_count_and_sets_hold_different_patients():
    train, probe = scanner_twin_datasets(_data(), SeedPlan(master=7))
    for a, b in zip(_epoch(train, 0), _epoch(train, 2), strict=True):
        assert torch.equal(a["input"], b["input"]) and torch.equal(a["target"], b["target"])
        assert a["subject_id"] == b["subject_id"]
    seeds = [{r["synthetic_seed"] for r in ds.split_records()} for ds in (train, probe)]
    assert not seeds[0] & seeds[1]
    item = probe[1]
    assert item["input"].shape == item["target"].shape == item["lesion_mask"].shape == (1, 32, 32)
    assert item["condition_index"] == 1 and item["lesion_mask"].sum() > 0
    assert probe[0]["lesion_mask"].sum() == 0  # healthy


def test_a_held_out_patient_in_training_is_refused(monkeypatch):
    seed = ScannerTwinFixedDataset.patient_seed

    def leak(self, patient_class, index):
        plan_split = self.split
        self.split = "train" if plan_split == "heldout" else plan_split
        try:
            return seed(self, patient_class, index)
        finally:
            self.split = plan_split

    monkeypatch.setattr(ScannerTwinFixedDataset, "patient_seed", leak)
    with pytest.raises(SplitLeakError):
        scanner_twin_datasets(_data(), SeedPlan(master=7))


def test_the_test_pass_copy_serves_held_out_patients_and_a_config_cannot_ask_for_them():
    copy = _twin().model_copy(update={"held_out_as_validation": True})
    _, served = scanner_twin_datasets(_data(copy), SeedPlan(master=7))
    assert served.split == "heldout" and len(served) == 4
    with pytest.raises(ValueError, match="set by the test pass"):
        _twin(held_out_as_validation=True)


def test_a_device_the_library_cannot_use_and_a_missing_feature_are_refused(monkeypatch):
    train, _ = scanner_twin_datasets(_data(), SeedPlan(master=7))
    train.bind_device("cpu")
    from spectramr_io import gpu

    monkeypatch.setattr(gpu, "available", lambda: False)
    with pytest.raises(ValueError, match="cannot simulate on cuda:0"):
        train.bind_device("cuda:0")
    with pytest.raises(ValueError, match="CPU or CUDA"):
        train.bind_device("mps")
    monkeypatch.setitem(sys.modules, "spectramr_io.patient_twin", None)
    with pytest.raises(ImportError, match="patient_twin"):
        scanner_twin_datasets(_data(), SeedPlan(master=7))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("output", ["image", "kspace"])
def test_a_cuda_run_simulates_the_cpu_runs_items_on_the_device(output):
    # A fixed item kept from before the device was bound must not be served after it.
    _, host = scanner_twin_datasets(_data(output=output), SeedPlan(master=7))
    _, probe = scanner_twin_datasets(_data(output=output), SeedPlan(master=7))
    probe[1]
    probe.bind_device("cuda")
    for i in range(len(probe)):
        want, got = host[i], probe[i]
        for key in ("input", "target", "measured_kspace", "sensitivity_complex", "mask"):
            assert got[key].is_cuda, key
            limit = 2e-5 * float(want[key].abs().max())
            assert float((got[key].cpu() - want[key]).abs().max()) <= limit, key
        assert (got["lesion_mask"].cpu() - want["lesion_mask"]).abs().mean() < 1e-3


def test_a_diffusion_protocol_without_a_sourced_adc_is_refused_at_construction():
    knee = _twin().model_copy(
        update={
            "patients": ["knee/healthy"],
            "protocols": _twin().protocols
            | {
                "dwi": _twin()
                .protocols["t1w"]
                .model_copy(update={"tr_ms": 4000.0, "te_ms": 90.0, "b_value": 1000.0})
            },
            "protocol_of": {"knee": ["dwi"]},
        }
    )
    with pytest.raises(ValueError, match="no ADC is sourced for 'knee'"):
        scanner_twin_datasets(_data(knee), SeedPlan(master=7))


def test_targets_stay_in_the_range_psnr_and_ssim_need():
    _, probe = scanner_twin_datasets(_data(), SeedPlan(master=7))
    for item in (probe[i] for i in range(len(probe))):
        assert item["target"].min() >= 0.0 and item["target"].max() <= 1.0


def test_kspace_output_serves_the_same_scan_as_coil_kspace():
    _, images = scanner_twin_datasets(_data(), SeedPlan(master=7))
    _, coils = scanner_twin_datasets(_data(output="kspace"), SeedPlan(master=7))
    image, scan = images[1], coils[1]
    assert scan["input"].shape == scan["target"].shape == (4, 32, 32)
    assert torch.equal(scan["input"], scan["input"] * scan["mask"])
    for key in ("input", "target"):
        combined = sense_adjoint(scan[key][None], scan["sensitivity_complex"][None])[0]
        torch.testing.assert_close(combined.abs(), image[key])


def test_kspace_output_of_one_coil_is_refused():
    with pytest.raises(ValueError, match="at least two coils"):
        scanner_twin_datasets(_data(_twin(n_coils=1), output="kspace"), SeedPlan(master=7))


@pytest.fixture(scope="module")
def visibility():
    twin = _twin().model_copy(
        update={
            "matrix": 64,
            "patients": ["brain/healthy", "brain/stroke/acute", "brain/tumour"],
            "protocols": ScannerTwinConfigSchema(
                protocols={
                    "t1w": {"tr_ms": 500, "te_ms": 15},
                    "t2w": {"tr_ms": 4000, "te_ms": 90},
                    "dwi": {"tr_ms": 4000, "te_ms": 90, "b_value": 1000},
                },
                protocol_of={"brain": ["t1w", "t2w", "dwi"]},
                patients=["brain/healthy"],
            ).protocols,
            "protocol_of": {"brain": ["t1w", "t2w", "dwi"]},
        }
    )
    train, _ = scanner_twin_datasets(_data(twin), SeedPlan(master=7))
    train.bind_device("cpu")
    return train.evaluation["lesion_cnr"]


def test_each_pathology_shows_on_its_own_contrasts(visibility):
    acute, tumour = visibility["brain/stroke/acute"], visibility["brain/tumour"]
    assert visibility["brain/healthy"] == {}
    assert acute["dwi"] > 3 and abs(acute["t1w"]) < 3
    assert tumour["t2w"] > 3 and abs(tumour["dwi"]) < 3


def test_a_session_that_never_shows_its_pathology_is_refused():
    session = SimpleNamespace(item="session", hidden_lesions="refuse")
    scan = SimpleNamespace(item="scan", hidden_lesions="refuse")
    hidden = {"brain/healthy": {}, "brain/stroke/acute": {"t1w": -1.1, "pdw": 0.5}}
    with pytest.raises(ValueError, match="no contrast of a session shows 'brain/stroke/acute'"):
        _require_a_contrast_that_shows_it(session, hidden)
    _require_a_contrast_that_shows_it(scan, hidden)
    told = SimpleNamespace(item="session", hidden_lesions="report")
    _require_a_contrast_that_shows_it(told, hidden)
    hidden["brain/stroke/acute"]["dwi"] = 5.9
    _require_a_contrast_that_shows_it(session, hidden)


def _coarse(matrix=None, scanners=None):
    base = _twin().model_dump(exclude={"held_out_as_validation"}) | {"matrix": 64}
    base["protocols"] = {"t1w": {"tr_ms": 500, "te_ms": 15, "matrix": matrix}}
    nominal = {"snr0": {"brain": 12.0}, "acceleration": 1.0, "b0_hz_max": 0.0}
    base["scanners"] = {"nominal": nominal | (scanners or {})}
    return scanner_twin_datasets(_data(ScannerTwinConfigSchema(**base)), SeedPlan(master=7))[1]


def test_a_coarse_acquisition_is_the_centre_of_the_fine_one_in_place_and_in_scale():
    item = _coarse(matrix=32, scanners={"snr0": {"brain": 1e6}})[0]
    assert item["input"].shape == item["target"].shape == (1, 64, 64)
    assert item["mask"].sum() == 32 * 32 and item["mask"][0, 16:48, 16:48].all()
    fine = _coarse(scanners={"snr0": {"brain": 1e6}})[0]
    centre = item["mask"] * fine["measured_kspace"] * fine["scale"]
    got = item["measured_kspace"] * item["scale"]
    # Each sample is taken at the same time in both: only float32 and the noise differ. Coils that
    # moved with the matrix left 5 percent here.
    assert (got - centre).abs().norm() < 1e-3 * centre.abs().norm()


def test_a_scan_is_judged_visible_at_the_resolution_it_acquires():
    seen = {}
    for matrix in (64, 16):
        base = _twin().model_dump(exclude={"held_out_as_validation"}) | {"matrix": 64}
        base["protocols"] = {"t1w": {"tr_ms": 4000, "te_ms": 90, "b_value": 1000, "matrix": matrix}}
        data = _data(ScannerTwinConfigSchema(**base))
        train, _ = scanner_twin_datasets(data, SeedPlan(master=7))
        train.bind_device("cpu")
        seen[matrix] = train.evaluation["lesion_cnr"]["brain/stroke/acute"]["t1w"]
    # Voxels 16 times larger carry 4 times the signal-to-noise, less what mixing takes away.
    assert seen[64] < seen[16] < 4 * seen[64]


def test_the_converter_changes_the_input_and_never_the_target():
    pytest.importorskip("spectramr_io.digitiser", reason="needs a spectramr_io with a digitiser")
    plain, coarse = (
        _coarse(scanners=s)[0] for s in (None, {"digitiser": {"bits": 6, "fill": 1.5}})
    )
    a, b = (i["target"] * i["scale"] for i in (plain, coarse))
    torch.testing.assert_close(a, b)
    a, b = (i["input"] * i["scale"] for i in (plain, coarse))
    assert (a - b).abs().norm() > 0.05 * a.norm()


@pytest.mark.parametrize(
    "over",
    [
        {"item": "stack", "neighbor_slices": 1},
        {"item": "course", "course": {}},
    ],
)
def test_k_space_of_a_kind_that_serves_none_is_refused(over):
    from spectramr.data.plane_spec.scanner_twin_options import scanner_twin_defects

    twin = _twin().model_copy(update=over)
    messages = [m for _, m in scanner_twin_defects(_data(twin, output="kspace"))]
    refusal = f"read by item: scan, phase_contrast, saturation, quantity, not by {over['item']}"
    assert any(refusal in m for m in messages), messages


def test_a_late_option_is_in_the_digest_only_where_it_is_set():
    def digest(config):
        state = json.dumps(stated(config), sort_keys=True).encode()
        return hashlib.blake2b(state, digest_size=16).hexdigest()

    off = ScannerTwinConfigSchema()
    nominal = off.scanners["nominal"]
    coils = nominal.coils.model_copy(
        update={"map_phase": "first_coil", "maps": "espirit", "maps_acs_lines": 16}
    )
    preset = nominal.model_copy(
        update={"line_pattern": "equispaced", "head_offset_mm": {"x": (0.0, 1.0)}, "coils": coils}
    )
    late = off.protocols["t1w"].model_copy(
        update={"averages": 2, "acquired_lines": 16, "echo_shift": 1.5, "target_averages": 3}
    )
    on = off.model_copy(
        update={
            "scanners": {"nominal": preset}, "protocols": off.protocols | {"t1w": late},
            "heldout_scanners": ["nominal"], "scan_sum": "separable", "phase_encode_axis": -1,
            "play_sum": "tissues",
        }
    )  # fmt: skip
    # Recorded before the options were marked in the schema: a change moves every run's digest.
    assert digest(off) == "52865aaa57c29fdc58109e73efef7aec"
    assert digest(on) == "d33eabe34a07a1d75d89a0e8de29dcc3"


def test_no_patient_is_rendered_where_the_item_measures_no_contrast():
    twin = SimpleNamespace(item="volume", scanners={"a": 0, "b": 0}, hidden_lesions="refuse")
    fields = {"a": 0.3, "b": 3.0}
    scanner = SimpleNamespace(classes={"brain/tumour": ()}, field_t=fields.get)  # no render
    found = _visibility(twin, scanner, None)
    assert found == {"brain/tumour at 0.3 T": {}, "brain/tumour at 3 T": {}}


def test_the_provenance_holds_what_the_limits_of_a_sequence_were_compared_with(tmp_path):
    pytest.importorskip("spectramr_io.sequence_limits", reason="needs a library with the limits")
    train, _ = scanner_twin_datasets(
        _data(_twin(sequence_limits={"b1_ut": 100})), SeedPlan(master=3)
    )
    train.write_provenance(tmp_path)
    record = json.loads((tmp_path / "scanner_twin" / "provenance.json").read_text())
    assert 0 < record["protocols"]["brain/t1w"]["limits"]["b1_ut"] < 100
    with pytest.raises(ValueError, match=r"protocols\.t1w.*b1_ut"):
        scanner_twin_datasets(_data(_twin(sequence_limits={"b1_ut": 1})), SeedPlan(master=3))


def test_ranks_split_the_epoch_one_process_would_simulate():
    from spectramr.data.plane.loader import SubjectsLoader

    def served(rank=0, world=1):
        train, _ = scanner_twin_datasets(_data(), SeedPlan(master=7))
        train.bind_schedule(ScheduleBook(len(train), _planner))
        train.set_epoch(1)
        loader = SubjectsLoader(train, batch_size=1, shuffle=False)
        loader = loader if world == 1 else loader.sharded(rank, world, pad=True)
        return list(loader)

    whole, shares = served(), [served(r, 2) for r in range(2)]
    assert [len(s) for s in shares] == [2, 2]
    for i, want in enumerate(whole):  # rank r holds the items r, r + 2, ...
        got = shares[i % 2][i // 2]
        assert got["subject_id"] == want["subject_id"]
        assert torch.equal(got["condition_index"], want["condition_index"])
        for key, value in want.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(got[key], value), key
