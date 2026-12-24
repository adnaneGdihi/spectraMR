"""The torchrun prefix parses as torchrun's own arguments and leaves the module to run."""

from __future__ import annotations

import pytest
from torch.distributed.run import get_args_parser

from spectramr.infrastructure.execution.process_group import process_group_args


@pytest.mark.parametrize("ranks", [2, "gpu"])
def test_torchrun_accepts_the_prefix(ranks):
    prefix = process_group_args(ranks, 29511)
    assert prefix[:2] == ["-m", "torch.distributed.run"]
    parsed = get_args_parser().parse_args([*prefix[2:], "train-distributed", "--config", "a.yaml"])
    assert (parsed.nnodes, parsed.nproc_per_node) == ("1", str(ranks))
    assert (parsed.master_addr, parsed.master_port) == ("127.0.0.1", 29511)
    assert parsed.module and parsed.training_script == "spectramr.cli"
    assert parsed.training_script_args == ["train-distributed", "--config", "a.yaml"]
