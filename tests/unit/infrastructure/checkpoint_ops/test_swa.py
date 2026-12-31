"""SPEC-LIFECYCLE-001 C2: the ``swa`` operation."""

import copy
import dataclasses

import pytest
import torch

from spectramr.config.schemas.checkpoint_ops.consolidation import SwaSchema
from spectramr.infrastructure.checkpoint_ops import swa as p

from ._consolidation_support import assert_draws, batches, context, kan_pair, run_state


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


def test_kan_step_files_on_two_grids_are_averaged_on_the_newest(tmp_path):
    first, second, x = kan_pair()
    want = first(x).detach()
    run_dir = _run_dir_with_steps(tmp_path, [1, 2, 3])
    by_step = {"step_00000001": first, "step_00000002": first, "step_00000003": second}
    config = SwaSchema(last_k=3, selection={"metric": "mse"}, barrier={"max_relative": 1e9})
    loaders = {"train": batches(), "val": [{"input": x, "target": want}]}
    ctx = dataclasses.replace(
        context([run_state(second)], config, loaders, copy.deepcopy(first)),
        source_paths=(run_dir / "checkpoints" / "step_00000003.pt",),
        read_state=lambda path: run_state(by_step[path.stem]),
    )
    state = p.Swa().run(ctx).state["models"]["generator"]
    assert torch.equal(state["0.grid"], second[0].grid)
    assert_draws(first, state, x, want)
