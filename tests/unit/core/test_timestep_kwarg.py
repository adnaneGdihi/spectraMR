"""The timestep binding rule; its full table is in ``strategies/mixins/test_utils.py``."""

from __future__ import annotations

from spectramr.core.timestep_kwarg import callable_cache_key, timestep_kwarg_for


def test_a_named_parameter_wins_over_the_kwargs_catch_all() -> None:
    def named(x: int, t: int = 0, **kwargs: int) -> int:
        return x + t

    def catch_all(x: int, **kwargs: int) -> int:
        return x

    assert timestep_kwarg_for(named) == "t"
    assert timestep_kwarg_for(catch_all) == "timesteps"
    assert timestep_kwarg_for(abs) is None


def test_bound_methods_of_two_instances_share_one_key() -> None:
    class Net:
        def forward(self, x: int, time: int) -> int:
            return x + time

    assert callable_cache_key(Net().forward) is callable_cache_key(Net().forward)
