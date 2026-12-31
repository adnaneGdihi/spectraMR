"""The host transfer of a logged step."""

import torch

from spectramr.pipelines.training.loop.csv_rows import host_logged_scalars


def test_scalars_come_back_as_floats_in_history_order():
    history = {"g_total_loss": torch.tensor(0.5), "d_total_loss": torch.tensor(0.25)}
    scalars, windows = host_logged_scalars(history, object(), drain_windows=False)
    assert list(scalars.items()) == [("g_total_loss", 0.5), ("d_total_loss", 0.25)]
    assert windows == frozenset()
