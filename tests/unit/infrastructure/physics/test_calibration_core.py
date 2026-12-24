"""Conditioning coil maps calibrate from the declared region of the measured input."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.physics import calibration_core as cc

pytestmark = pytest.mark.unit


def _line_core(n: int = 32, lines: int = 5) -> torch.Tensor:
    core = torch.zeros(n, n, dtype=torch.bool)
    core[:, n // 2 - lines // 2 : n // 2 - lines // 2 + lines] = True
    return core


def _config(**estimation: object) -> dict:
    return {"physics": {"coil_processing": {"estimation": estimation}}}


def _core_config(**estimation: object) -> dict:
    return _config(calibration_region="guaranteed_core", **estimation)


def _box_defect(core: torch.Tensor, method: str, acs: int) -> str | None:
    return cc.box_defect(method, acs, *cc.core_extent(core))


@pytest.mark.parametrize("acs", [6, 24])
def test_planted_a_box_wider_than_the_line_core_is_refused(acs: int) -> None:
    defect = _box_defect(_line_core(), "power_iter", acs)
    assert defect is not None and "centred 5x5 box" in defect and "acs_size <= 5" in defect


def test_a_box_inside_the_core_passes() -> None:
    assert _box_defect(_line_core(), "power_iter", 5) is None
    assert _box_defect(_line_core(), "espirit", 5) is None


def test_effective_estimation_fills_the_estimator_defaults() -> None:
    assert cc.effective_estimation({}) == ("power_iter", 24, 6)
    assert cc.effective_estimation(_config(method="espirit", acs_size=5, kernel_size=4)) == (
        "espirit",
        5,
        4,
    )


def test_the_region_defaults_to_the_full_input_acs_and_raises_on_an_unknown_value() -> None:
    assert cc.calibration_region({}) == "full_input_acs"
    assert cc.calibration_region(_core_config()) == "guaranteed_core"
    with pytest.raises(ConfigurationError, match="calibration_region='core'"):
        cc.calibration_region(_config(calibration_region="core"))


def test_the_record_stamps_region_box_and_kernel() -> None:
    assert cc.calibration_record(_config()) == {
        "region": "full_input_acs",
        "method": "power_iter",
        "acs_size": 24,
        "kernel_size": 6,
    }
    record = cc.calibration_record(_core_config(acs_size=5, kernel_size=5))
    assert (record["region"], record["acs_size"], record["kernel_size"]) == (
        "guaranteed_core",
        5,
        5,
    )


def _process(core: torch.Tensor) -> SimpleNamespace:
    """A process handing out one plane per shape, as ``guaranteed_core_plane`` caches it."""
    planes: dict = {}

    def plane(shape, _device):
        if shape not in planes:
            planes[shape] = torch.zeros(shape, dtype=torch.bool)
            h, w = core.shape
            h0, w0 = shape[0] // 2 - h // 2, shape[1] // 2 - w // 2
            planes[shape][h0 : h0 + h, w0 : w0 + w] = core
            planes[shape] = planes[shape][None, None].float()
        return planes[shape]

    return SimpleNamespace(guaranteed_core_plane=plane, calibration_readings={})


def _spy(monkeypatch) -> list[torch.Tensor]:
    seen: list[torch.Tensor] = []
    monkeypatch.setattr(cc, "estimate_smaps_from_measurement", lambda k, **_: seen.append(k))
    return seen


def test_the_default_region_hands_the_measurement_over_unchanged(monkeypatch) -> None:
    """``full_input_acs`` is the behaviour before the knob: no process read, no mask."""
    seen = _spy(monkeypatch)
    measurement = torch.randn(2, 8, 32, 32)
    cc.estimate_conditioning_smaps(measurement, process=None, config={}, log_scaled=False)
    assert seen[0] is measurement


def test_the_measurement_outside_the_core_never_reaches_the_estimator(monkeypatch) -> None:
    seen = _spy(monkeypatch)
    core = _line_core()
    measurement = torch.randn(2, 8, 32, 32)
    cc.estimate_conditioning_smaps(
        measurement, process=_process(core), config=_core_config(acs_size=5), log_scaled=False
    )
    assert torch.equal(seen[0], measurement * core.float())


def _verdict(process, config: dict, n: int = 32) -> str:
    try:
        cc.estimate_conditioning_smaps(
            torch.randn(1, 8, n, n), process=process, config=config, log_scaled=False
        )
    except ConfigurationError as exc:
        return f"refused: {exc}"
    return "admitted"


def _count_reads(monkeypatch) -> list[tuple]:
    calls: list[tuple] = []
    real = cc.read_core

    def counted(process, shape, device):
        calls.append(shape)
        return real(process, shape, device)

    monkeypatch.setattr(cc, "read_core", counted)
    return calls


@pytest.mark.parametrize("order", ["train_then_val", "val_then_train"])
def test_the_verdict_on_one_process_does_not_depend_on_which_path_ran_first(
    order, monkeypatch
) -> None:
    """Train admits acs 5; a validation config with acs 24 must still be refused after it."""
    _spy(monkeypatch)
    process = _process(_line_core())
    paths = {"train": _core_config(acs_size=5), "val": _core_config(acs_size=24)}
    first, second = order.split("_then_")
    got = {first: _verdict(process, paths[first]), second: _verdict(process, paths[second])}
    assert got["train"] == "admitted"
    assert got["val"].startswith("refused") and "acs_size=24" in got["val"]


def test_the_core_is_read_once_per_shape_and_a_second_shape_re_decides(monkeypatch) -> None:
    _spy(monkeypatch)
    reads = _count_reads(monkeypatch)
    process = _process(_line_core(n=32, lines=5))
    for _ in range(3):
        assert _verdict(process, _core_config(acs_size=5)) == "admitted"
    assert reads == [(32, 32)]
    assert _verdict(process, _core_config(acs_size=24)).startswith("refused")
    assert reads == [(32, 32)], "a cached reading is re-decided, never re-read"
    assert _verdict(process, _core_config(acs_size=5), n=64) == "admitted"
    assert reads == [(32, 32), (64, 64)]
    assert set(process.calibration_readings) == {(32, 32, "cpu"), (64, 64, "cpu")}


def test_planted_a_cached_admission_is_not_reused_for_a_process_whose_core_differs(
    monkeypatch,
) -> None:
    """Same shape, same config: a narrower core (another process, or a rebuilt plane) refuses."""
    _spy(monkeypatch)
    wide, narrow = _process(_line_core(lines=9)), _process(_line_core(lines=3))
    config = _core_config(acs_size=5)
    assert _verdict(wide, config) == "admitted"
    assert _verdict(narrow, config).startswith("refused")
    narrow.guaranteed_core_plane = wide.guaranteed_core_plane
    assert _verdict(narrow, config) == "admitted"
    wide.guaranteed_core_plane = _process(_line_core(lines=3)).guaranteed_core_plane
    assert _verdict(wide, config).startswith("refused")


def test_a_family_without_a_core_raises_the_audits_reason() -> None:
    def no_core(*_a):
        raise NotImplementedError("RadialKSpaceAccelerator declares no guaranteed ACS core.")

    process = SimpleNamespace(
        guaranteed_core_plane=no_core, calibration_readings={}, mask_type="radial"
    )
    reading, plane = cc.read_core(process, (32, 32), "cpu")
    assert (reading.status, plane) == ("no_core", None)
    with pytest.raises(ConfigurationError) as raised:
        cc.estimate_conditioning_smaps(
            torch.randn(1, 8, 32, 32), process=process, config=_core_config(), log_scaled=False
        )
    assert str(raised.value) == reading.why


@pytest.mark.parametrize(
    "process",
    [None, SimpleNamespace(q_sample=lambda *_a: None)],
    ids=["no_process", "rician_process_without_a_ladder"],
)
def test_planted_no_mask_ladder_raises_a_configuration_error(process) -> None:
    """A Rician process has no core plane: the audit leaves it unchecked, the runtime refuses it."""
    unchecked = cc.calibration_admission(
        True, "guaranteed_core", lambda: ("power_iter", 5), lambda: cc.CoreReading("no_ladder")
    )
    with pytest.raises(ConfigurationError) as raised:
        cc.estimate_conditioning_smaps(
            torch.randn(1, 8, 32, 32),
            process=process,
            config=_core_config(acs_size=5),
            log_scaled=False,
        )
    assert str(raised.value) == unchecked.reason and "no mask ladder" in unchecked.reason


def test_planted_a_boxless_estimator_on_a_declared_core_raises(monkeypatch) -> None:
    """rss reads no box, so the core is unchecked: never admitted at runtime either."""
    _spy(monkeypatch)
    config = _core_config(method="rss")
    expected = cc.calibration_admission(
        True, "guaranteed_core", lambda: ("rss", 24), lambda: cc.CoreReading("no_ladder")
    ).reason
    with pytest.raises(ConfigurationError) as raised:
        cc.estimate_conditioning_smaps(
            torch.randn(1, 8, 32, 32),
            process=_process(_line_core()),
            config=config,
            log_scaled=False,
        )
    assert str(raised.value) == expected and "rss estimator reads no centred box" in expected


def test_a_core_no_rung_keeps_whole_raises_a_configuration_error() -> None:
    """``random_cartesian``'s disc wider than the smallest rung's budget raises ValueError there."""

    def disc_too_wide(*_a):
        raise ValueError("random_cartesian's 1310-bin ACS disc exceeds the smallest rung's budget")

    process = SimpleNamespace(guaranteed_core_plane=disc_too_wide, calibration_readings={})
    with pytest.raises(ConfigurationError, match="disc exceeds the smallest rung"):
        cc.estimate_conditioning_smaps(
            torch.randn(1, 8, 32, 32), process=process, config=_core_config(), log_scaled=False
        )


def _admit(region: object, method: str = "power_iter", acs: int = 5, core=None, maps=True):
    core = core or cc.CoreReading("kept", height=32, width=32, side=5)
    return cc.calibration_admission(maps, region, lambda: (method, acs), lambda: core)


@pytest.mark.parametrize(
    ("region", "acs", "core", "outcome"),
    [
        ("guaranteed_core", 5, None, cc.ADMITTED),
        ("guaranteed_core", 6, None, cc.REFUSED),
        ("guaranteed_core", 5, cc.CoreReading("no_core", "no core"), cc.REFUSED),
        ("guaranteed_core", 5, cc.CoreReading("no_ladder"), cc.NOT_CHECKED),
        ("full_input_acs", 24, None, cc.NOT_CHECKED),
        (None, 24, None, cc.NOT_CHECKED),
        ("core", 5, None, cc.REFUSED),
    ],
)
def test_calibration_admission_checks_only_a_declared_core(region, acs, core, outcome) -> None:
    assert _admit(region, acs=acs, core=core).outcome == outcome


def test_calibration_admission_reads_the_core_only_for_a_box_estimator() -> None:
    def unread() -> cc.CoreReading:
        raise AssertionError("the core is read only for a box estimator on a declared core")

    assert cc.calibration_admission(True, "full_input_acs", lambda: ("power_iter", 24), unread)
    rss = cc.calibration_admission(True, "guaranteed_core", lambda: ("rss", 24), unread)
    assert rss.outcome == cc.NOT_CHECKED and "declared but not checked" in rss.reason


def test_an_unknown_core_status_raises() -> None:
    with pytest.raises(ValueError, match="unknown core status"):
        _admit("guaranteed_core", core=cc.CoreReading("kept_ish"))


def test_box_defect_compares_the_clamped_box_on_both_axes() -> None:
    assert cc.box_defect("power_iter", 5, 32, 32, 5) is None
    assert cc.box_defect("power_iter", 6, 32, 32, 5) is not None
    assert cc.box_defect("power_iter", 24, 4, 4, 4) is None
    assert cc.box_defect("power_iter", 24, 4, 32, 4) is not None
    assert cc.box_defect("power_iter", 24, 32, 4, 4) is not None
