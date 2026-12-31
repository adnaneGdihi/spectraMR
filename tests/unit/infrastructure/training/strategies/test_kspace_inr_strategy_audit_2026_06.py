"""Regression tests for the 2026-06 audit fixes to ``KSpaceINRStrategy``.

Covers the kspace_inr_strategy section of the 2026-05-31 strategy audit:

* **Silent zero-loss fallback** — ``_compute_losses_impl`` previously returned
  ``{"loss_total": tensor(0.0)}`` when the generator or ``batch['kspace']`` was
  missing, presenting a zero-gradient step that looks like training (CLAUDE.md
  pitfall #9/#10). Both branches must now ``raise RuntimeError``.
* **Docstring divergence** — the module docstring advertised a per-subject SIREN
  coordinate-MLP fit with an iFFT-to-image step that is not implemented; the
  loss is k-space-only. The docstring must no longer claim an image-domain
  ``iFFT`` step, and the happy path must still produce a k-space MAE loss.

Strategy methods are invoked on an ``object.__new__`` instance with tiny fakes
(no DI/env build needed), mirroring the sibling dispatch regression test.
"""

from __future__ import annotations

import types

import pytest
import torch

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies import kspace_inr_strategy
from spectramr.infrastructure.training.strategies.kspace_inr_strategy import (
    KSpaceINRStrategy,
)
from tests.utils.weight_table_stub import weight_table, weighted_computer


def _make(generator) -> KSpaceINRStrategy:
    """Build a strategy bypassing ``__init__`` (no DI/env build needed).

    The strategy was rewritten as a per-slice SIREN k-space fit (c81123411b); the
    two findings below are re-asserted against that contract, whose happy path is
    covered in ``test_kspace_inr_strategy.py``.
    """
    s = object.__new__(KSpaceINRStrategy)
    s.loop_state, s._loss_weight_table = LoopState(), weight_table({})
    s.env = types.SimpleNamespace(
        generator=generator,
        losses={},
        config=types.SimpleNamespace(model=types.SimpleNamespace(input_type="image")),
    )
    s.device = torch.device("cpu")
    s.inner_steps, s.inner_lr, s.lambda_dc, s.first_order = 1, 1e-3, 1.0, True
    s._grids = {}
    s.loss_computer = weighted_computer()
    return s


def _measured_batch() -> dict:
    return {"measured_kspace": torch.randn(1, 2, 4, 4), "mask": torch.ones(1, 1, 4, 4)}


# ---------------------------------------------------------------------------
# Finding 1: silent zero-loss fallback -> loud error
# ---------------------------------------------------------------------------


def test_missing_generator_raises():
    """generator is None -> loud RuntimeError, not a zero-loss step."""
    s = _make(generator=None)
    with pytest.raises(RuntimeError, match=r"requires self\.env\.generator"):
        s._compute_losses_impl(
            input_batch=torch.randn(1, 1, 4, 4),
            target_batch=torch.randn(1, 1, 4, 4),
            epoch=0,
            batch=_measured_batch(),
        )


def test_missing_kspace_raises():
    """batch lacks the measurement -> loud error, not a zero-loss step."""
    s = _make(generator=torch.nn.Identity())
    with pytest.raises(ValueError, match=r"measured_kspace"):
        s._compute_losses_impl(
            input_batch=torch.randn(1, 1, 4, 4),
            target_batch=torch.randn(1, 1, 4, 4),
            epoch=0,
            batch={},
        )


def test_no_silent_zero_loss_fallback_in_source():
    """The removed silent fallback must not reappear in the source."""
    import inspect

    src = inspect.getsource(KSpaceINRStrategy._compute_losses_impl)
    # The exact silent-fallback literal that was removed.
    assert 'return {"loss_total": torch.tensor(0.0' not in src


# ---------------------------------------------------------------------------
# Finding 3 / 2: docstring no longer advertises the unimplemented iFFT-to-image
# ---------------------------------------------------------------------------


def test_module_docstring_drops_unbacked_ifft_claim():
    """The module docstring must not claim an (unimplemented) iFFT-to-image step
    as the strategy's behaviour."""
    doc = kspace_inr_strategy.__doc__ or ""
    # The old docstring asserted "Then iFFT to image." as actual behaviour.
    assert "Then iFFT to image." not in doc
    # It must now state the k-space-only scope explicitly.
    assert "k-space" in doc.lower()
