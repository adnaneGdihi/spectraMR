"""The step metrics a strategy reports; bound into ``BaseTrainingStrategy``."""

from __future__ import annotations

from typing import Any

import torch


def get_last_metrics(self) -> dict[str, Any]:
    """Return the detached component metrics from the most recent step closure.

    Values stay **on-device** (#707). This used to be
    ``{k: float(v) ...}``, and `float(cuda_tensor)` IS `.item()` -- one host
    round-trip per component metric. `training_loop` calls this on EVERY
    iteration, outside the `log_interval` gate, so a GAN step publishing ~8-15
    component metrics paid 8-15 syncs per step and discarded the result on
    every non-logging step.

    What makes that notable is that the closures already keep these tensors
    on-device *deliberately*, with a "no sync: NN#9" comment naming this method
    as where conversion moved to. The conversion moved; the per-step call site
    did not, so the net sync count never changed.

    The loop's own batched conversion (`training_loop.py`, gated on
    `iteration % log_interval`) is now the only converter. Both consumers
    tolerate tensors: the loop detaches and defers, and `runners/run_explicit`
    already `.item()`s for its CSV and formats 0-dim tensors directly.
    """
    return dict(getattr(self, "_last_step_metrics", {}))


def declared_metric_keys(self) -> frozenset[str]:
    """Keys this strategy stamps that no config traversal can derive (#1682).

    The training CSV header is built ONCE at startup from the config
    (``training_loop`` ~:920) and the row writer is
    ``csv.DictWriter(..., extrasaction="ignore")`` -- so a stamped value
    whose key is absent from that header is measured and then silently
    thrown away. Most stamped keys ARE derivable: a loss named in
    ``config.losses`` arrives under its own name. A few are not, because the
    producer renames between the knob and the metric --
    ``losses.reconstruction.lambda_pre_dc_kspace`` is stamped as
    ``pre_dc_kspace_l1``. No resolver reading the config can bridge that
    rename, so the PRODUCER declares the key here instead of the header
    builder guessing it.

    Declare a key only under the same condition the step actually stamps it.
    An always-empty column is pitfall #15 in artifact form, and the header
    builder deliberately dropped two families of promised-but-unpopulated
    columns for exactly that reason.

    Base declares nothing, so this is a no-op for every strategy that does
    not override it. A loss computer's own stamped keys are declared through
    :attr:`forwards_loss_components` instead. The columns of
    :attr:`_metric_windows` are declared here, since every drain writes all of them.
    """
    windows = getattr(self, "_metric_windows", ())
    declared = frozenset(col for window in windows for col in window.columns)
    return declared | {"anchored_l2"} if getattr(self, "_parameter_penalty", None) else declared


def drain_window_metrics(self) -> dict[str, torch.Tensor]:
    """Window means of :attr:`_metric_windows` as 0-d device tensors; resets the windows.

    Called by the training loop on logged steps only, so the values ride the loop's
    single fused host transfer.
    """
    drained: dict[str, torch.Tensor] = {}
    for window in getattr(self, "_metric_windows", ()):
        drained.update(window.drain())
    return drained
