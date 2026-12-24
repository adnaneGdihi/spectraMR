"""The scheduler/container names are registered through ``env_names``."""

from __future__ import annotations

from spectramr.core import env, env_names, env_names_scheduler


def test_every_scheduler_name_is_in_the_registry_and_in_env() -> None:
    for name in env_names_scheduler.__all__:
        assert name in env_names.__all__
        assert getattr(env, name) is getattr(env_names_scheduler, name)
