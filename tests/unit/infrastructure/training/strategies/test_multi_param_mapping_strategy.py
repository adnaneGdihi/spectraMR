"""Regression tests for the Bloch-consistency mis-call in
``OneShotMultiParameterStrategy._compute_losses_impl``.

The Bloch signal-synthesis consistency term was called as
``self._bloch_loss(pred, observed, acquisition_params=acq)`` — passing a dict
as ``t1_ms`` — which raised a ``TypeError`` that was swallowed by a broad
``except Exception`` and logged as a warning. The advertised "physics anchor"
therefore never contributed (a facade, pitfall #16; warning-not-OK, #10).

The fix: call the loss with its real ``(t1, t2, pd, observed_contrasts,
acquisition_params)`` signature (via ``split_t1_t2_pd``), and fail loud when
``lambda>0`` but the required multi-contrast data is absent — no swallow.
"""

from __future__ import annotations

import inspect
import types
from typing import Any, cast

import pytest
import torch

from spectramr.config.schemas.training.multi_param_universal import UniversalMappingSchema
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.multi_param_mapping_strategy import (
    OneShotMultiParameterStrategy,
)
from spectramr.infrastructure.training.strategies.multi_param_terms import (
    lesion_weights,
    log_error,
    segmentation_loss,
)
from tests.utils.weight_table_stub import weight_table


def _make_strategy(gen, *, bloch_lambda: float, parameters=("t1", "t2", "pd")):
    s = object.__new__(OneShotMultiParameterStrategy)
    s.loop_state = LoopState()
    s._loss_weight_table = weight_table({})
    s.device = torch.device("cpu")
    s._log_sigmas = None
    s._mp_cfg = types.SimpleNamespace(
        parameters=list(parameters),
        bloch_consistency_lambda=bloch_lambda,
    )
    s.env = types.SimpleNamespace(generator=gen)
    return s


def _param_gen():
    return lambda x: {
        "t1": torch.full((1, 1, 4, 4), 800.0),
        "t2": torch.full((1, 1, 4, 4), 80.0),
        "pd": torch.ones(1, 1, 4, 4),
    }


class _RecordingGen:
    """Callable spy so a test can assert the generator was never reached."""

    def __init__(self, fn):
        self._fn = fn
        self.calls: list[tuple] = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self._fn(*args, **kwargs)


def test_no_swallow_in_source() -> None:
    src = inspect.getsource(OneShotMultiParameterStrategy)
    # The broad swallow-to-warning is gone; the correct call is present.
    assert "except Exception" not in src
    assert 'logger.warning("Bloch consistency loss failed' not in src
    assert "split_t1_t2_pd(pred)" in src
    assert "observed_contrasts=observed" in src


def test_lambda_positive_without_data_fails_loud() -> None:
    # lambda>0 but no acquisition_params / observed_contrasts -> raise, not warn.
    s = _make_strategy(_param_gen(), bloch_lambda=0.5)
    with pytest.raises(ValueError, match="acquisition_params"):
        s._compute_losses_impl(
            torch.randn(1, 1, 4, 4),
            torch.randn(1, 1, 4, 4),
            epoch=0,
            batch={"observed_contrasts": torch.randn(1, 2, 4, 4)},  # no acq params
        )


def _targets():
    return {
        "t1": torch.full((1, 1, 4, 4), 900.0),
        "t2": torch.full((1, 1, 4, 4), 80.0),
        "pd": torch.ones(1, 1, 4, 4),
    }


def test_lambda_zero_skips_bloch_cleanly() -> None:
    s = _make_strategy(_param_gen(), bloch_lambda=0.0)
    out = s._compute_losses_impl(
        torch.randn(1, 1, 4, 4),
        torch.randn(1, 1, 4, 4),
        epoch=0,
        batch={"observed_contrasts": torch.randn(1, 2, 4, 4), **_targets()},
    )
    assert "loss_bloch" not in out
    # Only T1 differs from its target: the relative error log(900 / 800).
    assert out["g_total_loss"].item() == pytest.approx(torch.tensor(900 / 800).log().item(), rel=1e-5)


def test_a_parameter_nothing_would_train_raises() -> None:
    """The network's ``t1_ms`` missed the declared ``t1``, and its loss vanished without an error."""
    batch = {"observed_contrasts": torch.randn(1, 2, 4, 4), **_targets()}
    args = (torch.randn(1, 1, 4, 4), torch.randn(1, 1, 4, 4), 0)

    def named_ms(x):
        maps = _param_gen()(x)
        return {"t1_ms": maps["t1"], "t2_ms": maps["t2"], "pd": maps["pd"]}

    out = _make_strategy(named_ms, bloch_lambda=0.0)._compute_losses_impl(*args, batch=batch)
    assert {"loss_t1", "loss_t2", "loss_pd"} <= set(out)
    absent = _make_strategy(_param_gen(), bloch_lambda=0.0, parameters=("t1", "adc"))
    with pytest.raises(ValueError, match="does not return"):
        absent._compute_losses_impl(*args, batch=batch)
    del batch["t2"]
    with pytest.raises(ValueError, match=r"no target for \['t2'\]"):
        _make_strategy(_param_gen(), bloch_lambda=0.0)._compute_losses_impl(*args, batch=batch)


def test_bloch_term_reads_diffusion_weighting_and_per_sample_values() -> None:
    from spectramr.models.losses.bloch_signal_synthesis_consistency_loss import (
        BlochSignalSynthesisConsistencyLoss,
    )

    one = torch.ones(2, 1, 2, 2)
    b = torch.tensor([0.0, 1000.0])
    table = [{"TR_ms": 4000.0, "TE_ms": 90.0, "FA_deg": 90.0, "b_s_per_mm2": b}]
    signal = (1 - torch.exp(-4000 * one / 800)) * torch.exp(-90 * one / 80)
    observed = signal * torch.exp(-b.view(2, 1, 1, 1) * 1e-3)
    loss = BlochSignalSynthesisConsistencyLoss()
    maps = (800 * one, 80 * one, one, observed, table)
    assert loss(*maps, adc=1e-3 * one).item() < 1e-12
    with pytest.raises(ValueError, match="adc"):
        loss(*maps)


def test_bloch_term_contributes_when_data_present() -> None:
    s = _make_strategy(_param_gen(), bloch_lambda=1.0)
    batch = {
        "observed_contrasts": torch.randn(1, 2, 4, 4),
        "acquisition_params": [
            {"TR_ms": 600.0, "TE_ms": 12.0, "FA_deg": 70.0},
            {"TR_ms": 4000.0, "TE_ms": 80.0, "FA_deg": 90.0},
        ],
    }
    out = s._compute_losses_impl(
        torch.randn(1, 1, 4, 4), torch.randn(1, 1, 4, 4), epoch=0, batch=batch
    )
    assert "loss_bloch" in out
    assert out["loss_bloch"].item() > 0.0
    assert torch.isfinite(out["g_total_loss"])


# ---------------------------------------------------------------------------
# A7: ``observed_contrasts`` is read then handed STRAIGHT to ``gen()``.
#
# Pre-fix, ``observed = batch.get("observed_contrasts") if isinstance(batch,
# dict) else input_batch`` meant:
#   * a dict batch missing the key passed ``None`` into the generator (an
#     opaque arity crash naming nothing), and
#   * a non-dict batch silently substituted a DIFFERENT tensor, fitting
#     T1/T2/PD against the wrong observations.
#
# The actionable ``ValueError`` further down is gated on
# ``bloch_consistency_lambda > 0``, so a lambda-0 arm could never reach it —
# it just ran ``gen(None)`` and returned a zero loss with no error at all.
# Every test below therefore uses ``bloch_lambda=0.0``, which is the case that
# genuinely discriminates the fix, and spies on the generator: the guard now
# raises BEFORE the forward pass.
# ---------------------------------------------------------------------------


def test_missing_observed_contrasts_raises_before_the_generator() -> None:
    gen = _RecordingGen(_param_gen())
    s = _make_strategy(gen, bloch_lambda=0.0)

    with pytest.raises(ValueError) as exc:
        s._compute_losses_impl(
            torch.randn(1, 1, 4, 4),
            torch.randn(1, 1, 4, 4),
            epoch=0,
            batch={"image": torch.randn(1, 1, 4, 4), "target": torch.randn(1, 1, 4, 4)},
        )

    assert gen.calls == [], "the generator must never be called with None"
    msg = str(exc.value)
    assert "observed_contrasts" in msg
    # Text unique to the new pre-generator guard, so this cannot be satisfied
    # by the older lambda-gated message (which also says "observed_contrasts").
    assert "substituting the input tensor" in msg
    # The debugging affordance: what the batch actually supplied. Asserted on
    # the captured string, not via ``match=`` — the list renders as
    # ``['image', 'target']`` and ``[...]`` is a regex character class.
    assert "'image'" in msg
    assert "'target'" in msg


def test_non_dict_batch_raises_instead_of_substituting_input_batch() -> None:
    # A one-element tensor: ``batch = kwargs.get("batch") or {}`` calls
    # ``bool()``, which a multi-element tensor would reject before the guard.
    gen = _RecordingGen(_param_gen())
    s = _make_strategy(gen, bloch_lambda=0.0)

    with pytest.raises(ValueError) as exc:
        s._compute_losses_impl(
            torch.randn(1, 1, 4, 4),
            torch.randn(1, 1, 4, 4),
            epoch=0,
            batch=torch.ones(1),
        )

    assert gen.calls == []
    msg = str(exc.value)
    assert "observed_contrasts" in msg
    # Non-dict batches report the type rather than a key list.
    assert "'Tensor'" in msg


def test_absent_batch_kwarg_reports_an_empty_supplied_list() -> None:
    gen = _RecordingGen(_param_gen())
    s = _make_strategy(gen, bloch_lambda=0.0)

    with pytest.raises(ValueError) as exc:
        s._compute_losses_impl(torch.randn(1, 1, 4, 4), torch.randn(1, 1, 4, 4), epoch=0)

    assert gen.calls == []
    assert "[]" in str(exc.value)


def test_present_observed_contrasts_reaches_the_generator_unchanged() -> None:
    # Happy path: the guard does not fire and the generator receives the real
    # observations object, not a substitute.
    gen = _RecordingGen(_param_gen())
    s = _make_strategy(gen, bloch_lambda=0.0)
    observed = torch.randn(1, 2, 4, 4)

    out = s._compute_losses_impl(
        torch.randn(1, 1, 4, 4),
        torch.randn(1, 1, 4, 4),
        epoch=0,
        batch={"observed_contrasts": observed, **_targets()},
    )

    assert len(gen.calls) == 1
    assert gen.calls[0][0][0] is observed
    assert torch.isfinite(out["g_total_loss"])


def test_the_input_batch_substitution_is_gone_from_source() -> None:
    """The other half of A7, and a DIFFERENT property from "a missing key raises".

    ``observed = batch.get(...) if isinstance(batch, dict) else input_batch``
    silently estimated the parameter maps from a single contrast when the batch
    was not a dict -- a different objective under the same arm name, with no
    error to notice. A raise-based test cannot see a substitution that was
    removed; only the source can.
    """
    import inspect

    src = inspect.getsource(OneShotMultiParameterStrategy)
    assert "else input_batch" not in src


def _built_via_init(monkeypatch, cls=OneShotMultiParameterStrategy):
    """The real ``__init__`` body over a stub reconstruction parent, uncertainty weighting on."""
    from spectramr.config.schemas.training.base import MultiParameterTrainingConfigSchema
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    def _stub_init(self, *a, **k):
        self.config = types.SimpleNamespace(
            parallel=None,
            training=types.SimpleNamespace(
                spin_sde=None,
                multi_parameter=MultiParameterTrainingConfigSchema(
                    parameters=["t1", "t2"],
                    uncertainty_weighting=True,
                    bloch_consistency_lambda=0.0,
                ),
            ),
        )
        self.device = torch.device("cpu")
        self.env = types.SimpleNamespace(
            opt_g=torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1),
            generator=lambda x: {"t1": x[:, :1] * 2.0, "t2": x[:, 1:] * 3.0},
        )
        self._owned_modules = {}
        self._owned_wrappers = {}
        self.loop_state = LoopState()
        self._loss_weight_table = weight_table({})

    monkeypatch.setattr(ReconstructionTrainingStrategy, "__init__", _stub_init)
    return cls()


def test_log_sigmas_are_an_owned_module_with_an_unchanged_checkpoint_key(monkeypatch) -> None:
    """#2629: the holder is registered for DDP but is not an attribute, so the
    checkpoint still carries ``params._log_sigmas`` and an old checkpoint loads."""
    s = _built_via_init(monkeypatch)
    assert s.owned_modules()["_log_sigmas"].value is s._log_sigmas
    state = s.strategy_state_dict()
    assert sorted(state["params"]) == ["_log_sigmas"] and state["modules"] == {}

    x = torch.randn(1, 2, 4, 4)
    batch = {"observed_contrasts": x, "t1": torch.zeros(1, 1, 4, 4), "t2": torch.ones(1, 1, 4, 4)}
    s._compute_losses_impl(x, x, 0, batch=batch)["g_total_loss"].backward()
    assert s._log_sigmas.grad is not None and s._log_sigmas.grad.abs().sum() > 0

    fresh = _built_via_init(monkeypatch)
    fresh.load_strategy_state_dict({"params": {"_log_sigmas": torch.tensor([0.5, -0.5])}})
    assert torch.equal(fresh._log_sigmas.detach(), torch.tensor([0.5, -0.5]))
    assert fresh.owned_modules()["_log_sigmas"]() is fresh._log_sigmas


def test_lesion_boost_weighs_lesion_voxels_and_needs_a_mask() -> None:
    mask, lesion = torch.ones(1, 1, 2, 2), torch.zeros(1, 1, 2, 2)
    lesion[..., 0, 0] = 1
    wrong = torch.ones(1, 1, 2, 2)
    wrong[..., 0, 0] = torch.e
    batch = {"lesion_mask": lesion}
    error = [
        log_error(wrong, torch.ones(1, 1, 2, 2), "pd", lesion_weights(batch, mask, b)).item()
        for b in (0.0, 9.0)
    ]
    assert error == pytest.approx([1 / 4, 10 / 13], rel=1e-5)
    with pytest.raises(ValueError, match="lesion_boost needs"):
        lesion_weights({}, mask, 9.0)


def test_a_lesion_no_contrast_shows_does_not_train_the_segmentation() -> None:
    target = torch.zeros(2, 1, 4, 4)
    target[:, :, :2] = 1
    logits = torch.zeros(2, 1, 4, 4, requires_grad=True)
    segmentation_loss(logits, target, torch.tensor([[5.0, 0.0], [1.0, -2.0]])).backward()
    assert logits.grad is not None
    assert logits.grad[0, 0, :2].all() and not logits.grad[1, 0, :2].any()
    assert logits.grad[1, 0, 2:].all()


def test_the_contrast_term_reads_the_withheld_mask_not_the_supervised_parameters() -> None:
    strategy = _make_strategy(_param_gen(), bloch_lambda=0.0)
    strategy._mp_cfg.contrast_weight = 1.0
    batch = {**_targets(), "reference_contrasts": torch.ones(1, 2, 4, 4)}
    pred = {name: value.clone() for name, value in _targets().items()}
    pred["contrasts"] = torch.zeros(1, 2, 4, 4)
    full = strategy._losses_of(pred, torch.zeros(1, 2, 4, 4), batch)
    half = strategy._losses_of(pred, torch.zeros(1, 2, 4, 4), batch, torch.tensor([[1.0, 0.0]]))
    assert full["loss_contrasts"] == 1.0
    assert half["loss_contrasts"] == 0.5


def test_contrasts_without_flags_keep_the_bits_of_l1_loss() -> None:
    strategy = _make_strategy(_param_gen(), bloch_lambda=0.0)
    strategy._mp_cfg.contrast_weight = 1.0
    reference = torch.rand(2, 3, 33, 31, generator=torch.Generator().manual_seed(0))
    batch = {**_targets(), "reference_contrasts": reference}
    pred = {name: value.clone() for name, value in _targets().items()}
    pred["contrasts"] = torch.zeros_like(reference)
    loss = strategy._losses_of(pred, torch.zeros(1, 2, 4, 4), batch)["loss_contrasts"]
    assert torch.equal(loss, torch.nn.functional.l1_loss(pred["contrasts"], reference))


def test_a_course_objective_owns_the_losses_reset_and_finalize() -> None:
    strategy = object.__new__(OneShotMultiParameterStrategy)
    strategy.loop_state, strategy._loss_weight_table = LoopState(), weight_table({})
    maps = torch.tensor(3.0)
    strategy._course = types.SimpleNamespace(
        step=lambda batch: (maps, {"loss_maps": batch, "loss_total": batch})
    )
    out = cast(Any, strategy)._compute_losses_impl(None, None, 0, batch=maps)
    assert out == {"g_total_loss": 3, "loss_maps": 3}


def test_a_scan_agent_declares_its_networks() -> None:
    block = types.SimpleNamespace(uncertainty_weighting=False, scan_agent=object())
    config = types.SimpleNamespace(training=types.SimpleNamespace(multi_parameter=block))
    declared = OneShotMultiParameterStrategy.owned_module_declarations(config)
    assert ("_agent_nets", "optimized_module") in declared


def test_partial_truth_skips_a_missing_map_and_the_default_refuses_it() -> None:
    from spectramr.config.schemas.training.base import MultiParameterTrainingConfigSchema

    pred = {"t1": torch.ones(1, 1, 2, 2), "t2": torch.ones(1, 1, 2, 2)}
    s = OneShotMultiParameterStrategy.__new__(OneShotMultiParameterStrategy)
    keys: dict[str, Any] = {"parameters": ["t1", "t2"], "bloch_consistency_lambda": 0.0}
    s._mp_cfg = MultiParameterTrainingConfigSchema(**keys)
    with pytest.raises(ValueError, match="no target"):
        s._supervised(pred, {"t1": pred["t1"]})
    s._mp_cfg = MultiParameterTrainingConfigSchema(**keys, partial_truth=True)
    assert s._supervised(pred, {"t1": pred["t1"]}) == [(0, "t1")]


def _universal_batch(n: int = 8) -> dict:
    """Two items of one contrast; the second has no map truth (a real scan)."""
    maps = torch.full((2, 2, n, n), 2**-0.5, dtype=torch.complex64)
    image = torch.rand(2, 1, n, n)
    return {
        "observed_contrasts": image,
        "reference_contrasts": torch.rand(2, 1, n, n),
        "contrast_kspace": fft2c(image[:, :, None] * maps[:, None]),
        "contrast_mask": torch.ones(2, 1, n, n),
        "sensitivity_complex": maps,
        "acquisition_params": [{"TR_ms": 4000.0, "TE_ms": 90.0, "b_s_per_mm2": 0.0}],
        "t1": torch.full((2, 1, n, n), 900.0),
        "t2": torch.full((2, 1, n, n), 90.0),
        "pd": torch.ones(2, 1, n, n),
        **{f"has_{k}": torch.tensor([True, False]) for k in ("t1", "t2", "pd")},
    }


def test_items_without_maps_train_on_the_measurement_only() -> None:
    n = 8
    strategy = _make_strategy(None, bloch_lambda=0.0)
    strategy._mp_cfg = types.SimpleNamespace(
        parameters=["t1", "t2", "pd"], bloch_consistency_lambda=0.0, partial_truth=True,
        contrast_weight=1.0, likelihood="none", universal=UniversalMappingSchema(replay={}),
    )  # fmt: skip
    batch = _universal_batch(n)
    values = {"t1_ms": 800.0, "t2_ms": 80.0, "pd": 0.8, "contrasts": 0.5}
    pred = {k: torch.full((2, 1, n, n), v, requires_grad=True) for k, v in values.items()}
    out = strategy._losses_of(pred, batch["observed_contrasts"], batch)
    grads = torch.autograd.grad(
        out["loss_t1"] + out["loss_t2"] + out["loss_pd"],
        [pred[k] for k in ("t1_ms", "t2_ms", "pd")],
        retain_graph=True,
    )
    assert all(g[0].any() and not g[1].any() for g in grads)
    measured = torch.autograd.grad(
        out["loss_replay"] + out["loss_contrasts"], [pred["t1_ms"], pred["contrasts"]]
    )
    assert all(g[1].any() for g in measured)
    # A batch that has no map key at all keeps the measured-data terms.
    bare = {k: v for k, v in batch.items() if k not in ("t1", "t2", "pd", "reference_contrasts")}
    out = strategy._losses_of(pred, batch["observed_contrasts"], bare)
    assert not {"loss_t1", "loss_t2", "loss_pd"} & set(out)
    assert out["loss_contrasts"].detach() == 0.0 and out["loss_replay"].detach() > 0.0


def test_the_terms_are_declared_as_metric_columns() -> None:
    strategy = _make_strategy(None, bloch_lambda=0.5)
    strategy._mp_cfg = types.SimpleNamespace(parameters=["t1"], bloch_consistency_lambda=0.5)
    strategy.config = types.SimpleNamespace(model=types.SimpleNamespace(model_type="unet"))
    strategy.env = None
    assert {"loss_t1", "loss_bloch"} <= strategy.declared_metric_keys()
    strategy._course = object()
    assert "loss_t1" not in strategy.declared_metric_keys()
