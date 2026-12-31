"""``_average_reps``: the NEX repetition average, its leave-one-out frame and its refusals."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.data.nex_averaging import reduce_reps as _average_reps
from tests.utils.nex_oracle import phase_align


def test_average_reps_complex_mean_is_plain_mean() -> None:
    torch.manual_seed(0)
    reps = [torch.randn(1, 2, 4, 4, dtype=torch.complex64) for _ in range(3)]
    assert torch.allclose(_average_reps(reps, "complex_mean"), torch.stack(reps).mean(0))


def test_average_reps_phase_aligned_recovers_signal_under_global_drift() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 2, 8, 8, dtype=torch.complex64)
    reps = [x, x * torch.exp(torch.tensor(2.0j)), x * torch.exp(torch.tensor(-1.3j))]
    aligned = _average_reps(reps, "phase_aligned_mean")
    assert torch.allclose(aligned.abs(), x.abs(), atol=1e-4)  # coherent, no cancellation
    cancelled = _average_reps(reps, "complex_mean")
    assert cancelled.abs().sum() < aligned.abs().sum()


def test_average_reps_phase_aligned_matches_the_physics_reduction() -> None:
    """The loader's NEX target is the reduction the pseudo-GT reference uses."""
    from tests.utils.nex_oracle import phase_aligned_mean

    torch.manual_seed(1)
    reps = [torch.randn(3, 2, 8, 8, dtype=torch.complex64) for _ in range(3)]
    expected = torch.stack([phase_align(r, reps[0]) for r in reps]).mean(0)
    torch.testing.assert_close(
        _average_reps(reps, "phase_aligned_mean"), expected, atol=1e-6, rtol=1e-5
    )
    loo = _average_reps(reps, "phase_aligned_mean", exclude_index=1)
    torch.testing.assert_close(
        loo, phase_aligned_mean([reps[0], reps[2]], reps[1]), atol=1e-6, rtol=1e-5
    )


def test_average_reps_single_rep_passthrough() -> None:
    r = torch.randn(1, 2, 4, 4, dtype=torch.complex64)
    assert torch.allclose(_average_reps([r], "phase_aligned_mean"), r)


def test_average_reps_unknown_mode_raises() -> None:
    r = torch.randn(1, 2, 4, 4, dtype=torch.complex64)
    with pytest.raises(ValueError, match="target_mode"):
        _average_reps([r, r], "bogus")


def test_average_reps_exclude_index_drops_the_input_rep() -> None:
    """Leave-one-out target averages only the retained reps."""
    torch.manual_seed(0)
    reps = [torch.randn(1, 2, 4, 4, dtype=torch.complex64) for _ in range(3)]
    loo = _average_reps(reps, "complex_mean", exclude_index=0)
    expected = torch.stack(reps[1:]).mean(0)  # reps 1,2 only
    assert torch.allclose(loo, expected)


def test_average_reps_exclude_index_none_is_all_reps() -> None:
    """exclude_index=None (default) is byte-identical to the legacy average."""
    torch.manual_seed(1)
    reps = [torch.randn(1, 2, 4, 4, dtype=torch.complex64) for _ in range(3)]
    assert torch.allclose(
        _average_reps(reps, "complex_mean", exclude_index=None),
        _average_reps(reps, "complex_mean"),
    )


def test_average_reps_exclude_leaving_one_rep_passes_through() -> None:
    """Two reps, exclude one → the single retained rep (no empty mean).

    ``complex_mean`` returns it untouched; ``phase_aligned_mean`` returns it in
    the excluded (input) repetition's frame, as every leave-one-out mean is.
    """
    torch.manual_seed(2)
    reps = [torch.randn(1, 2, 4, 4, dtype=torch.complex64) for _ in range(2)]
    assert torch.allclose(_average_reps(reps, "complex_mean", exclude_index=0), reps[1])
    torch.testing.assert_close(
        _average_reps(reps, "phase_aligned_mean", exclude_index=0),
        phase_align(reps[1], reps[0]),
    )


def test_average_reps_leave_one_out_is_anchored_to_the_input_frame() -> None:
    """#1863: the leave-one-out mean sits in the excluded (input) repetition's frame.

    Asserted on the COMPLEX value. The test this replaces compared ``.abs()``,
    which both anchor conventions pass identically -- only their phase differs.
    """
    torch.manual_seed(3)
    x = torch.randn(1, 2, 8, 8, dtype=torch.complex64)
    reps = [x * torch.exp(torch.tensor(2.7j)), x, x * torch.exp(torch.tensor(-0.9j))]
    loo = _average_reps(reps, "phase_aligned_mean", exclude_index=0)
    torch.testing.assert_close(loo, reps[0], atol=1e-5, rtol=1e-5)


def _first_retained_anchor(reps: list[torch.Tensor], exclude_index: int) -> torch.Tensor:
    """The retired convention, reproduced so the test can show it goes red."""
    kept = [r for i, r in enumerate(reps) if i != exclude_index]
    ref = kept[0]
    aligned = [
        r * torch.exp(-1j * torch.angle((r * ref.conj()).sum(dim=(-2, -1), keepdim=True)))
        for r in kept
    ]
    return torch.stack(aligned).mean(0)


def _global_phase_deg(target: torch.Tensor, reference: torch.Tensor) -> float:
    """``angle(sum target * conj(reference))`` in degrees."""
    return float(torch.rad2deg(torch.angle((target * reference.conj()).sum())))


def test_average_reps_first_retained_anchor_misses_the_input_frame() -> None:
    """Planted violation: the old anchoring leaves the target at rep 1's phase."""
    torch.manual_seed(4)
    x = torch.randn(1, 2, 8, 8, dtype=torch.complex64)
    reps = [x * torch.exp(torch.tensor(1j * p)) for p in (0.0, 2.0, -1.2)]
    old = _first_retained_anchor(reps, exclude_index=0)
    new = _average_reps(reps, "phase_aligned_mean", exclude_index=0)
    assert abs(_global_phase_deg(old, reps[0])) == pytest.approx(np.degrees(2.0), abs=0.5)
    assert abs(_global_phase_deg(new, reps[0])) < 0.5
