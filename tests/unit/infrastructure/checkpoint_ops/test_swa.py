"""SPEC-LIFECYCLE-001 C2: the ``swa`` operation."""

import pytest

from spectramr.infrastructure.checkpoint_ops import swa as p


def _run_dir_with_steps(tmp_path, steps):
    ckpt = tmp_path / "checkpoints"
    ckpt.mkdir()
    for s in steps:
        (ckpt / f"step_{s:08d}.pt").write_bytes(b"x")
    return tmp_path


def test_a_parent_with_fewer_than_last_k_step_files_raises_naming_the_steps(tmp_path):
    run_dir = _run_dir_with_steps(tmp_path, [100, 200])
    with pytest.raises(p.InsufficientStepFilesError, match=r"last_k=3.*only 2.*\[100, 200\]"):
        p.swa_ingredient_paths(run_dir, 3)


def test_the_last_k_steps_are_ordered_by_step_number_not_file_name(tmp_path):
    run_dir = _run_dir_with_steps(tmp_path, [2, 10, 100000000])
    got = [int(f.stem.split("_")[1]) for f in p.swa_ingredient_paths(run_dir, 2)]
    assert got == [10, 100000000]


def test_best_files_are_ignored_and_one_step_in_two_formats_is_ambiguous(tmp_path):
    run_dir = _run_dir_with_steps(tmp_path, [1, 2])
    (tmp_path / "checkpoints" / "best.pt").write_bytes(b"x")
    assert len(p.swa_ingredient_paths(run_dir, 2)) == 2
    (tmp_path / "checkpoints" / "step_00000002.safetensors").write_bytes(b"x")
    with pytest.raises(p.AmbiguousStepFileError):
        p.swa_ingredient_paths(run_dir, 2)
