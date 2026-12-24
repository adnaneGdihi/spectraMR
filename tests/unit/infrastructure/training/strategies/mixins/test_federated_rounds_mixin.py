"""FederatedRoundsMixin: its train_step delegates to the base train step, so the chains apply."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from spectramr.infrastructure.training.strategies.federated_dp_conformal_strategy import (  # noqa: E402
    FederatedDPConformalULFStrategy,
)
from spectramr.infrastructure.training.strategies.mixins.federated_rounds_mixin import (  # noqa: E402
    FederatedRoundsMixin,
)


def test_federated_train_step_is_declared_as_delegating_to_the_base() -> None:
    assert FederatedRoundsMixin.__dict__["delegates_to_base_train_step"] is True


def test_federated_strategy_may_declare_chains_it_delegates_to_base() -> None:
    from spectramr.config.schemas.adapters import AdaptersConfigSchema

    st = object.__new__(FederatedDPConformalULFStrategy)
    st.config = SimpleNamespace(
        adapters=AdaptersConfigSchema.model_validate(
            {"pre_loss_target": [{"name": "magnitude_from_complex"}]}
        )
    )
    st._build_adapter_chains()
    assert st.validation_applies_declared_chains() is True
