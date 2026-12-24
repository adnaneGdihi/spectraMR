"""SPEC-LIFECYCLE-001 U7: the held-out test pass writes one variance map per slice."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spectramr.infrastructure.reporting.test_split.variance_writer import (
    VARIANCE_SUBDIR,
    VarianceMapWriter,
    attach_variance_writer,
)

pytestmark = pytest.mark.unit


def test_each_slice_of_a_rung_gets_its_variance_map(tmp_path):
    members = torch.randn(4, 2, 1, 6, 6)  # [N, B, C, H, W]
    batch = {"file_id": ["a.h5", "b.h5"], "slice_index": torch.tensor([3, 4])}
    writer = VarianceMapWriter(tmp_path)
    writer.observe(members, batch_data=batch, batch_index=7, rung="R4")
    names = sorted(p.name for p in writer.paths)
    assert names == ["a.h5_3_R4_b7_0_variance.npy", "b.h5_4_R4_b7_1_variance.npy"]
    got = np.load(writer.paths[1])
    assert np.allclose(got, members[:, 1].var(0, unbiased=False).numpy(), atol=1e-6)


def test_a_batch_without_identifiers_still_writes_distinct_names(tmp_path):
    writer = VarianceMapWriter(tmp_path)
    writer.observe(torch.randn(2, 2, 4, 4), batch_data=None, batch_index=0, rung="R2")
    assert len({p.name for p in writer.paths}) == 2


def test_the_writer_attaches_only_for_a_posterior_ensemble(tmp_path):
    def cfg(n):
        return SimpleNamespace(
            validation=SimpleNamespace(sampling=SimpleNamespace(ensemble_samples=n))
        )

    strategy = SimpleNamespace()
    assert attach_variance_writer(cfg(1), strategy, tmp_path) is None
    assert not hasattr(strategy, "_test_variance_writer")
    writer = attach_variance_writer(cfg(3), strategy, tmp_path)
    assert strategy._test_variance_writer is writer and writer.out_dir == tmp_path / VARIANCE_SUBDIR
    assert attach_variance_writer(SimpleNamespace(validation=None), strategy, tmp_path) is None
