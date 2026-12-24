"""Where an arm's inference passes live: the default folder and its reverse-keyed children."""

from __future__ import annotations

from pathlib import Path

from spectramr.core.run_artifacts import (
    LEGACY_TIMESTEPS_OVERRIDE_KEY,
    REVERSE_MODE_OVERRIDE_KEY,
    inference_dir,
    keyed_inference_dirs,
    override_key,
    pass_key_of,
    trained_run_of,
    user_overrides_from_lines,
)


def test_keyed_passes_are_listed_by_key_and_map_back_to_their_arm(tmp_path: Path) -> None:
    arm = tmp_path / "arm"
    o = ['validation.scoring.compute=["psnr"]']
    for mode, obs, ov in (
        ("single_call_dc", None, ()),
        ("replace_freeze_dc_t0", "measurement", ()),
        (None, None, o),
        ("additive", None, o),
    ):
        inference_dir(arm, mode, obs, ov).mkdir(parents=True)
    (arm / "inference" / "logs").mkdir()  # the default pass's own tree is not a keyed pass
    found = keyed_inference_dirs(arm)
    h = override_key(o)
    assert list(found) == [
        f"additive_override_{h}",
        f"override_{h}",
        "replace_freeze_dc_t0_measurement",
        "single_call_dc",
    ]
    for key, path in found.items():
        assert pass_key_of(path) == key and trained_run_of(path) == arm


def test_a_run_without_reverse_passes_lists_none(tmp_path: Path) -> None:
    assert keyed_inference_dirs(tmp_path) == {}
    (tmp_path / "inference").mkdir()
    (tmp_path / "inference" / "final_eval.json").write_text("{}")
    assert keyed_inference_dirs(tmp_path) == {}
    assert pass_key_of(tmp_path / "inference") is None
    assert pass_key_of(tmp_path / "reverse_additive") is None  # not under inference/
    assert pass_key_of(tmp_path / "override_ab") is None


def test_an_override_set_keys_its_own_pass_whatever_its_order(tmp_path: Path) -> None:
    a, b = "validation.scoring.compute=[\"psnr\"]", "data.loader.batch_size=1"
    key = override_key([a, b])
    assert key == override_key([b, a]) and key != override_key([a]) and override_key([]) is None
    assert inference_dir(tmp_path, overrides=[a, b]) == tmp_path / "inference" / f"override_{key}"
    combined = inference_dir(tmp_path, "additive", "state", [a, b])
    assert combined.name == f"reverse_additive_state_override_{key}"
    # An override-keyed pass is verified against its arm's test partition like any other.
    assert trained_run_of(inference_dir(tmp_path, overrides=[a])) == tmp_path
    assert trained_run_of(combined) == tmp_path


def test_the_caller_s_lines_are_those_no_inference_flag_owns() -> None:
    lines = [
        "--override",
        f"{REVERSE_MODE_OVERRIDE_KEY}=additive",
        f"{LEGACY_TIMESTEPS_OVERRIDE_KEY}=29",
        " validation.scoring.compute=[\"psnr\"] ",
    ]
    assert user_overrides_from_lines(lines) == ['validation.scoring.compute=["psnr"]']
