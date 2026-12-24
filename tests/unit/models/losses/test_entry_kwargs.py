"""Entry kwargs routing: unknown keys and controlled-argument clashes raise (paired with ``entry_kwargs.py``)."""

from __future__ import annotations

import pytest

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.losses.entry_kwargs import reject_unroutable_kwargs, resolve_entry_kwargs


@pytest.mark.unit
def test_declared_and_controlled_kwargs_merge() -> None:
    assert resolve_entry_kwargs("helmholtz_pde", {"k_sq": 2.0}) == {"k_sq": 2.0}
    assert resolve_entry_kwargs("data_consistency", {}, {"lambda_dc": 0.5}) == {"lambda_dc": 0.5}


@pytest.mark.unit
def test_an_unknown_key_names_the_loss_the_key_and_the_accepted_set() -> None:
    with pytest.raises(ConfigurationError, match=r"'helmholtz_pde'.*\['nope'\].*\['k_sq'\]"):
        reject_unroutable_kwargs("helmholtz_pde", {"nope": 1})


@pytest.mark.unit
def test_a_controlled_key_clash_raises() -> None:
    with pytest.raises(ConfigurationError, match=r"\['lambda_dc'\].*fixed"):
        resolve_entry_kwargs("data_consistency", {"lambda_dc": 1.0}, {"lambda_dc": 0.5})
