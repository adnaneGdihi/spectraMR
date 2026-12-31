"""OperatorIdBCHTrainingStrategy reads the framework's input/target roles (#1773)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr.infrastructure.training.strategies import (  # noqa: E402
    operator_id_bch_strategy as bch,
)
from tests.unit.operator_id.test_operator_id_strategy import _make_strategy, _tb  # noqa: E402


def test_the_operator_acts_on_the_clean_target_and_is_scored_on_the_degraded_input(
    monkeypatch,
) -> None:
    """The M4Raw route delivers one repetition as ``input`` and the repetition mean
    as ``target``. The strategy read them the other way, so exp(Omega) was applied
    to the single repetition and fitted to the mean: the inverse of the operator
    the arm's hypothesis names."""
    seen: dict[str, torch.Tensor] = {}
    real_expm = bch.expm_multiply

    def _spy_expm(omega, x, **kw):
        seen.setdefault("operand", x.detach().clone())
        return real_expm(omega, x, **kw)

    monkeypatch.setattr(bch, "expm_multiply", _spy_expm)
    strat = _make_strategy()
    real_mmd = strat.mmd_loss

    def _spy_mmd(pushed, observed):
        seen["observed"] = observed.detach().clone()
        return real_mmd(pushed, observed)

    strat.mmd_loss = _spy_mmd

    torch.manual_seed(0)
    degraded = torch.randn(2, 1, 16, 16, dtype=torch.complex64)
    clean = torch.randn(2, 1, 16, 16, dtype=torch.complex64)
    out = strat._compute_losses_impl(degraded, clean, epoch=0, batch=_tb(clean, degraded))

    assert torch.isfinite(out["g_total_loss"])
    assert torch.equal(seen["operand"], clean)
    assert torch.equal(seen["observed"], degraded)


def test_the_strategy_declares_the_two_losses_it_builds() -> None:
    """#1956: bch_m4raw listed them under ``losses.complex`` / ``losses.image``,
    keys the schema drops; the strategy is where they are built and weighted."""
    from spectramr.infrastructure.training.strategies.operator_id_bch_strategy import (
        OperatorIdBCHTrainingStrategy,
    )

    assert OperatorIdBCHTrainingStrategy.inline_losses == frozenset({"pushforward_mmd"})
    assert set(OperatorIdBCHTrainingStrategy.required_losses) == {"structured_gaussian_nll"}
    assert OperatorIdBCHTrainingStrategy.folds_image_losses is False


def test_a_contrast_index_outside_the_declared_vocabulary_raises() -> None:
    """M4Raw's CONTRAST_MAP has PD=3; the arms declare num_contrasts=3 (T1/T2/FLAIR)."""
    import types

    import pytest
    import torch

    from spectramr.data.batch_types import BatchAdapter
    from spectramr.infrastructure.training.strategies.operator_id_bch_strategy import (
        OperatorIdBCHTrainingStrategy,
    )

    strat = object.__new__(OperatorIdBCHTrainingStrategy)
    strat._op_cfg = types.SimpleNamespace(contrast_field_conditioning=True, num_contrasts=3)
    x = torch.zeros(2, 1, 4, 4)

    def batch(idx):
        return BatchAdapter.from_dict(
            {"input": x, "target": x, "contrast_idx": torch.tensor(idx), "field_coord": torch.zeros(2)}
        )

    strat._conditioning(2, torch.device("cpu"), batch([0, 2]))
    with pytest.raises(RuntimeError, match="num_contrasts"):
        strat._conditioning(2, torch.device("cpu"), batch([0, 3]))


def test_typed_operator_id_block_is_returned_as_is() -> None:
    import types

    from spectramr.config.schemas.training.operator_id import OperatorIDConfig
    from spectramr.infrastructure.training.strategies.operator_id_bch_strategy import (
        OperatorIdBCHTrainingStrategy,
    )

    typed = OperatorIDConfig(bch_order=1)
    training = types.SimpleNamespace(operator_id=typed)
    host = types.SimpleNamespace(config=types.SimpleNamespace(training=training))
    assert OperatorIdBCHTrainingStrategy._resolve_operator_config(host) is typed


def test_missing_operator_id_block_is_refused_naming_it() -> None:
    import types

    import pytest

    from spectramr.infrastructure.training.strategies.operator_id_bch_strategy import (
        OperatorIdBCHTrainingStrategy,
    )

    host = types.SimpleNamespace(config=types.SimpleNamespace(training=types.SimpleNamespace(operator_id=None)))
    with pytest.raises(ValueError, match=r"training\.operator_id"):
        OperatorIdBCHTrainingStrategy._resolve_operator_config(host)


def _built_with(**entries: dict):
    import types

    from spectramr.config.schemas.loss import LossComponentConfig, LossConfigSchema

    strat = object.__new__(bch.OperatorIdBCHTrainingStrategy)
    strat.device = torch.device("cpu")
    domain = {"structured_gaussian_nll": "complex_losses", "pushforward_mmd": "image_losses"}
    lists: dict[str, list] = {}
    for name, kwargs in entries.items():
        lists.setdefault(domain[name], []).append(
            LossComponentConfig(name=name, weight=1.0, kwargs=kwargs)
        )
    strat.config = types.SimpleNamespace(
        losses=LossConfigSchema(policy={"output_domain": "image"}, **lists)
    )
    strat._build_losses()
    return strat


def test_entry_kwargs_reach_the_nll_and_mmd_losses() -> None:
    routed = bch.OperatorIdBCHTrainingStrategy.routed_loss_kwargs
    assert routed == frozenset({"structured_gaussian_nll", "pushforward_mmd"})
    strat = _built_with(
        structured_gaussian_nll={"reduction": "sum", "eps": 1e-3},
        pushforward_mmd={"sigmas": (1.0, 2.0), "unbiased": False},
    )
    assert (strat.nll_loss.reduction, strat.nll_loss.eps) == ("sum", 1e-3)
    assert (strat.mmd_loss.sigmas, strat.mmd_loss.unbiased) == ((1.0, 2.0), False)
    assert _built_with().nll_loss.reduction == "mean"


def test_unknown_nll_entry_kwarg_raises() -> None:
    with pytest.raises(Exception, match="bogus"):
        _built_with(structured_gaussian_nll={"bogus": 1})


def test_no_posterior_column_is_reported_without_laplace() -> None:
    strat = _make_strategy()
    strat._op_cfg = strat._op_cfg.model_copy(update={"operator_posterior": "none"})

    (reporter,) = strat._step_reporters()

    assert reporter.report(None) == {}
