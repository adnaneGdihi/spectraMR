"""Planted refusals for :mod:`spectramr.infrastructure.builders.kwarg_fate`.

Fake constructor classes only: no model is built and no ModelFactory is constructed.
"""

from __future__ import annotations

from types import SimpleNamespace


class _Reader:
    def __init__(self, in_channels: int = 1, **kwargs: object) -> None:
        self.args = (in_channels, kwargs)


class _Refuser(_Reader):
    """A class whose constructor refuses keys (the generator's ``model_kwarg_refusals``)."""

    @staticmethod
    def model_kwarg_refusals(kw: dict, *, out_channels: int | None) -> list:
        from spectramr.models.generators.kspace_cold_diffusion_generator import KwargRefusal

        refused = [KwargRefusal((k,), f"{k} refused") for k in ("gate", "gain_mode", "attention_type")]
        return [r for r in refused if r.keys[0] in kw] + [KwargRefusal((), "keyless")]


def _settings(model_kwargs: dict, **model_fields: object) -> SimpleNamespace:
    model = SimpleNamespace(model_type="fake", model_kwargs=model_kwargs, **model_fields)
    return SimpleNamespace(model=model)


def _dc_settings(model_kwargs: dict) -> SimpleNamespace:
    from spectramr.config.schemas.physics import DataConsistencyConfig

    settings = _settings(model_kwargs)
    settings.physics = SimpleNamespace(data_consistency=DataConsistencyConfig(method="hard"))
    return settings


def test_settings_refusals_keep_the_keyless_record_and_judge_only_hooked_classes() -> None:
    from spectramr.infrastructure.builders.kwarg_fate import settings_kwarg_refusals

    refusals = settings_kwarg_refusals(_dc_settings({"gate": 1}), model_cls=_Refuser)
    assert [(r.keys, r.message) for r in refusals] == [(("gate",), "gate refused"), ((), "keyless")]
    assert settings_kwarg_refusals(_dc_settings({"gate": 1}), model_cls=_Reader) == []


def test_a_resolver_refusal_is_one_keyless_record(monkeypatch) -> None:
    import spectramr.infrastructure.builders.generator_kwargs as gk
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.builders.kwarg_fate import settings_kwarg_refusals

    def refuse(config, **kw):
        raise ConfigurationError("data.processing declares no kspace_percentile")

    monkeypatch.setattr(gk, "resolve_generator_kwargs", refuse)
    (record,) = settings_kwarg_refusals(_dc_settings({"gate": 1}), model_cls=_Refuser)
    assert record.keys == () and record.message.startswith("ConfigurationError: data.processing")


def test_an_unresolvable_model_has_no_refusals() -> None:
    """The registry checks own an unknown model_type; the refusals must not crash on it."""
    from spectramr.infrastructure.builders.kwarg_fate import settings_kwarg_refusals

    settings = _settings({"gate": 1})
    settings.model.model_type = "no_such_model_registered"
    assert settings_kwarg_refusals(settings) == []
