"""``validation.scoring.compute`` is validated against registry-or-emitted (cohort review T0.5)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import MetricsMixin
from spectramr.models.capabilities import StrategyCapabilities


def _host(emitted: frozenset[str]):
    class _Host(MetricsMixin):
        capabilities = StrategyCapabilities(emitted_metrics=emitted)

    return _Host()


def _overriding_host(emitted: frozenset[str]):
    """A strategy whose own ``validation_step`` writes ``val_loss``, as ``ModelValidationMixin`` does."""

    class _Host(MetricsMixin):
        capabilities = StrategyCapabilities(emitted_metrics=emitted)

        def validation_step(self, input_batch, target_batch, **kwargs):
            return {"val_loss": 0.0}

    return _Host()


def _registered(name: str) -> bool:
    return name in {"psnr", "ssim", "hfen"}


@pytest.fixture(autouse=True)
def _registry(monkeypatch):
    import spectramr.core.metrics.registry as reg

    monkeypatch.setattr(reg.MetricsRegistry, "is_registered", staticmethod(_registered))


def _chosen(host, names: list[str]) -> list[str]:
    """The registry names the one owner, ``validation_metric_set``, scores for ``host``."""
    from spectramr.infrastructure.training.strategies.mixins.validation_metric_set import (
        validation_metric_set,
    )

    config = SimpleNamespace(validation=SimpleNamespace(scoring=SimpleNamespace(compute=names)))
    return list(validation_metric_set(config, type(host)).registry)


def test_emitted_names_are_accepted_and_removed_from_the_computer_list() -> None:
    host = _host(frozenset({"val_field_mse", "val_field_bias"}))
    assert _chosen(host, ["psnr", "field_mse", "field_bias"]) == ["psnr"]


def test_declaring_strategy_raises_on_an_ownerless_name() -> None:
    """The planted violation: a typo that used to become a missing column."""
    host = _host(frozenset({"val_field_mse"}))
    with pytest.raises(ValueError, match="never be computed"):
        _chosen(host, ["psnr", "field_typo"])


def test_silent_strategy_raises_on_an_ownerless_name_too() -> None:
    """An undeclared emitted set no longer turns a missing column into an INFO line."""
    host = _host(frozenset())
    with pytest.raises(ValueError, match="crlb_objective"):
        _chosen(host, ["psnr", "crlb_objective"])


def test_a_metric_named_twice_raises() -> None:
    host = _host(frozenset())
    with pytest.raises(ValueError, match="twice"):
        _chosen(host, ["psnr", "ssim", "psnr"])


def test_val_loss_is_owned_by_a_validation_step_that_writes_it() -> None:
    host = _overriding_host(frozenset({"val_field_mse"}))
    assert _chosen(host, ["val_loss", "ssim"]) == ["ssim"]


def test_val_loss_is_owned_on_the_metrics_mixin_path() -> None:
    """``MetricsMixin.validation_step`` writes ``val_loss`` through ``validation_objective``."""
    host = _host(frozenset({"val_field_mse"}))
    assert _chosen(host, ["val_loss", "ssim"]) == ["ssim"]


def test_universal_keys_are_the_same_on_both_default_paths() -> None:
    from spectramr.core.metrics.validation_names import UNIVERSAL_VALIDATION_KEYS
    from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
        universal_validation_keys,
    )
    from spectramr.infrastructure.training.strategies.mixins.model_validation import (
        ModelValidationMixin,
    )
    from spectramr.infrastructure.training.strategies.mrf_acquisition_strategies import (
        ConformalMRFDictlessReconStrategy,
    )
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    for cls in (
        type(_host(frozenset())),
        type(_overriding_host(frozenset())),
        ReconstructionTrainingStrategy,
        ConformalMRFDictlessReconStrategy,
    ):
        assert universal_validation_keys(cls) == UNIVERSAL_VALIDATION_KEYS
    assert "val_loss" in UNIVERSAL_VALIDATION_KEYS and ModelValidationMixin


def test_the_rule_is_read_from_the_one_owner_not_a_local_copy() -> None:
    """#2819: the runtime consumes the core rule the audit also reads, through one owner.

    The audit once kept its own registry-only copy of this rule and rejected
    ``val_loss``, which every run writes; a local copy here would start the same drift.
    """
    import inspect

    from spectramr.infrastructure.training.strategies.mixins import validation_metric_set as vms

    assert "selected_validation_metrics(" in inspect.getsource(vms.validation_metric_set)
    runtime = inspect.getsource(MetricsMixin._get_validation_metrics_computer)
    assert "validation_metric_set(" in runtime and "partition_validation_compute" not in runtime
    assert not hasattr(MetricsMixin, "_registry_backed_validation_metrics")


# ---------------------------------------------------------------------------
# #2839: an all-emitted compute list builds an empty computer, not the default set
# ---------------------------------------------------------------------------


def _validating_host(emitted: frozenset[str], compute: list[str] | None):
    """A host whose config carries only a real ``validation`` block; no model is built."""
    from spectramr.config.schemas.validation import ValidationConfigSchema

    host = _host(emitted)
    host.device = torch.device("cpu")
    host.config = SimpleNamespace(
        validation=ValidationConfigSchema(scoring={"compute": compute, "primary": "val_loss"})
    )
    return host


def test_all_emitted_compute_list_builds_a_computer_with_no_metrics() -> None:
    """The planted case: PSNR/SSIM/MSE used to be substituted for the empty registry list."""
    host = _validating_host(frozenset({"crlb_objective"}), ["crlb_objective"])
    computer = host._get_validation_metrics_computer(host.config)
    assert computer.get_metric_names() == []
    # The selector still resolves its direction through the (empty) computer.
    assert computer.config.primary_metric == "val_loss"


def test_explicitly_empty_compute_list_builds_a_computer_with_no_metrics() -> None:
    host = _validating_host(frozenset(), [])
    assert host._get_validation_metrics_computer(host.config).get_metric_names() == []


def test_undeclared_compute_list_inherits_training_metrics() -> None:
    """The documented default: ``compute: None`` inherits ``training.metrics``."""
    host = _validating_host(frozenset(), None)
    host.config.metrics = SimpleNamespace(compute=["ssim"])
    assert host._get_validation_metrics_computer(host.config).get_metric_names() == ["ssim"]


def test_a_config_without_a_metrics_block_raises_rather_than_defaulting() -> None:
    """It used to get a third default ([psnr, ssim, mse]); the schema now forbids it."""
    host = _validating_host(frozenset(), None)
    # A config with no metrics attribute fails on the typed read; one with metrics=None
    # fails in the resolver. Either way nothing defaults.
    with pytest.raises((TypeError, AttributeError), match=r"[Mm]etrics"):
        host._get_validation_metrics_computer(host.config)


def test_validation_step_skips_the_forward_when_no_registry_metric_is_requested(monkeypatch) -> None:
    """The strategy's output need not be an image; nothing scores it unasked, val_loss is still written."""
    from spectramr.infrastructure.training.strategies.mixins import metrics_mixin

    class _Gen:
        def eval(self):
            pass

        def train(self):
            pass

        def __call__(self, *a, **k):
            raise AssertionError("generator ran for a computer with no metrics")

    seen = {}

    def _objective(strategy, inp, tgt, prediction, ctx, batch_data, **kw):
        seen["prediction"] = prediction
        return torch.tensor(0.25)

    monkeypatch.setattr(metrics_mixin, "validation_objective", _objective)
    host = _validating_host(frozenset({"crlb_objective"}), ["crlb_objective"])
    host.env = SimpleNamespace(generator=_Gen())
    host.config.model = SimpleNamespace(model_domain="image", input_type="image")
    host.config.adapters = None
    host.adapter_chains = {}
    out = host.validation_step(torch.rand(2, 6, 2), torch.rand(2, 5))
    assert set(out) == {"val_loss"} and float(out["val_loss"]) == 0.25
    assert seen["prediction"] is None
