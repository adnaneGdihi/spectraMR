"""``get_model_factory`` takes no config, and the deleted unknown-model policy stays deleted.

F18 (smoke_audit_20260521 round 10): ``experiment_118_symbolic_regression``
crashed at pipeline build with ``'NoneType' object has no attribute
'unknown_model_policy'`` because the policy-resolution step dereferenced a
``config`` documented as optional. The policy itself was deleted on 2026-09-03
(#1338): every creation path raises ``ModelCreationError`` on a name the
registry does not hold, the fallback handler returned ``None`` on every call,
and the stored policy had no reader, so the "warn" fallback advertised a
degradation that never existed. The ``config`` argument survived only to read the
unread ``strict_model_kwargs``, deleted in kwargs step 2b. What stays pinned here: the
retired arguments are refused, and an unknown model type raises rather than degrading.
"""

from __future__ import annotations

import pytest


def test_get_model_factory_returns_one_shared_factory() -> None:
    from spectramr.models.factories.model_factory import get_model_factory

    assert get_model_factory() is get_model_factory()


@pytest.mark.parametrize(
    "retired", [{"strict": True}, {"strict_kwargs": True}, {"config": None}]
)
def test_get_model_factory_refuses_the_retired_arguments(retired: dict) -> None:
    """Each selected a deleted policy or the unread strict_model_kwargs knob, nothing else."""
    from spectramr.models.factories.model_factory import get_model_factory

    with pytest.raises(TypeError):
        get_model_factory(**retired)


def test_factory_no_longer_accepts_the_deleted_policy() -> None:
    from spectramr.models.factories.model_factory import ModelFactory

    with pytest.raises(TypeError):
        ModelFactory(unknown_model_policy="warn_fallback")
    with pytest.raises(TypeError):
        ModelFactory(strict_kwargs_default=True)
    assert not hasattr(ModelFactory(), "_unknown_model_policy")
    assert not hasattr(ModelFactory(), "_fallback_handler")


def test_unknown_generator_type_raises_instead_of_degrading() -> None:
    """The planted violation for the deleted fallback: no policy softens this."""
    from spectramr.models.factories.model_factory import ModelCreationError, get_model_factory

    with pytest.raises(ModelCreationError, match="not registered"):
        get_model_factory().create_generator("no_such_model_type_2026_09_03")
