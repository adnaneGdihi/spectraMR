"""Regression: three ``config_health_checker`` checks were silently broken.

2026-06-11 infrastructure audit.

* ``check_declared_losses_registered`` compared the raw-case YAML loss name
  against an all-lowercase registry set, so CamelCase registered aliases
  (``MMDLoss``, ``SSDULoss``, …) false-failed the audit at *error* severity.
* ``check_field_strength_declared`` did ``getattr(<dict>, "tags")`` on the
  dict-typed ``metadata`` field, so ULF detection was always False (false-pass).
* ``check_acceleration_present`` matched only the literal ``"kspace"``, so the
  more common k-space dataset types (``m4raw`` / ``fastmri_kspace`` / …) were
  silently exempted from the "must declare acceleration" rule (false-pass).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar

from spectramr.infrastructure.validation.config_health_checker import (
    ConfigHealthChecker,
)


def _checker_with_registry(loss_names):
    checker = ConfigHealthChecker()
    # Short-circuit _lazy_load_registries (it returns early when the model
    # registry is already populated) and inject a known loss registry.
    checker._model_registry = set()
    checker._strategy_registry = set()
    checker._loss_registry = {n.lower() for n in loss_names}
    return checker


def test_declared_losses_registered_compares_case_insensitively():
    checker = _checker_with_registry({"mmd", "ssdu"})
    cfg = SimpleNamespace(
        losses=SimpleNamespace(
            image_losses=[SimpleNamespace(name="MMD", enabled=True)],
            kspace_losses=[],
            complex_losses=[],
        )
    )
    results = checker.check_declared_losses_registered(cfg)
    failures = [r for r in results if not r.passed]
    assert not failures, f"case variant of a canonical name failed: {[r.message for r in failures]}"


def test_declared_losses_registered_refuses_a_former_alias_and_names_the_canonical():
    """PLANTED (owner decision 2026-11-26): `MMDLoss` and `mse` are retired spellings."""
    checker = _checker_with_registry({"mmd", "l2"})
    cfg = SimpleNamespace(
        losses=SimpleNamespace(
            image_losses=[SimpleNamespace(name="MMDLoss", enabled=True)],
            kspace_losses=[SimpleNamespace(name="mse", enabled=True)],
            complex_losses=[],
        )
    )
    failures = [r for r in checker.check_declared_losses_registered(cfg) if not r.passed]
    by_key = {r.yaml_keys[0]: r.message for r in failures}
    assert len(failures) == 2
    assert "'mmd'" in by_key["losses.image_losses"]
    assert "'l2'" in by_key["losses.kspace_losses"]


def test_declared_losses_registered_still_rejects_truly_unknown():
    checker = _checker_with_registry({"mmdloss"})
    cfg = SimpleNamespace(
        losses=SimpleNamespace(
            image_losses=[SimpleNamespace(name="DefinitelyNotALoss", enabled=True)],
            kspace_losses=[],
            complex_losses=[],
        )
    )
    results = checker.check_declared_losses_registered(cfg)
    assert any(not r.passed for r in results)


def test_field_strength_declared_fires_for_ulf_dict_metadata():
    checker = ConfigHealthChecker()
    cfg = SimpleNamespace(
        physics=SimpleNamespace(field_strength=None),
        metadata={"tags": ["ulf", "translation"]},
    )
    result = checker.check_field_strength_declared(cfg)
    assert result.passed is False
    assert result.severity == "error"


def test_field_strength_declared_passes_when_b0_present():
    checker = ConfigHealthChecker()
    cfg = SimpleNamespace(
        physics=SimpleNamespace(field_strength=0.3),
        metadata={"tags": ["ulf"]},
    )
    assert checker.check_field_strength_declared(cfg).passed is True


def test_acceleration_present_covers_full_kspace_family():
    checker = ConfigHealthChecker()
    for ds in ("m4raw", "fastmri_kspace", "bart_kspace", "ismrmrd_kspace"):
        cfg = SimpleNamespace(data=SimpleNamespace(dataset_type=ds))
        # No ``acceleration`` block → must NOT be silently exempted.
        result = checker.check_acceleration_present(cfg)
        assert result.passed is False, f"{ds} was wrongly exempted from acceleration check"


def test_acceleration_present_skips_non_kspace():
    checker = ConfigHealthChecker()
    cfg = SimpleNamespace(data=SimpleNamespace(dataset_type="image_pairs"))
    assert checker.check_acceleration_present(cfg).passed is True


# ── check_advertised_options — de-vacuum (2026-06-12 follow-up) ────────
#
# The pitfall-#9 guard was vacuous: no model defines OPTION_SCHEMA, so the
# check always passed with a reassuring "all in advertised set" line while
# validating nothing. Two upgrades, both pinned here:
#   1. The OPTION_SCHEMA error path works when a model DOES declare one.
#   2. The signature half moved to the model_kwargs_reach_the_constructor witness.


class _SchemaModel:
    OPTION_SCHEMA: ClassVar[dict] = {"attention_type": ["spatial", "cross"]}

    def __init__(self, in_channels=1, attention_type="spatial"):
        pass


def _cfg_with_kwargs(model_type, kwargs):
    return SimpleNamespace(
        model=SimpleNamespace(model_type=model_type, model_kwargs=kwargs)
    )


def _patched_checker(monkeypatch, cls):
    import spectramr.models.registry as registry_mod

    monkeypatch.setattr(registry_mod, "get_model_class", lambda name: cls)
    return ConfigHealthChecker()


def test_option_schema_violation_is_error(monkeypatch):
    checker = _patched_checker(monkeypatch, _SchemaModel)
    cfg = _cfg_with_kwargs("m", {"attention_type": "dual_domain"})
    results = checker.check_advertised_options(cfg)
    errors = [r for r in results if not r.passed and r.severity == "error"]
    assert errors, "OPTION_SCHEMA violation must be a hard error"
    assert "dual_domain" in errors[0].message


def _adaptive_cfg(target_rate, base=8.0, center_fraction=0.08):
    adaptive = SimpleNamespace(enabled=True, target_rate=target_rate)
    return SimpleNamespace(
        undersampling=SimpleNamespace(
            adaptive=adaptive, base_acceleration=base, center_fraction=center_fraction
        )
    )


def test_adaptive_target_rate_accepts_the_acs_inclusive_budget():
    # 0.08 + 0.92/8 = 0.195: the fraction the fixed 8x control realises.
    checker = ConfigHealthChecker()
    assert checker.check_acceleration_adaptive_target_rate_consistent(_adaptive_cfg(0.195)).passed
    assert checker.check_acceleration_adaptive_target_rate_consistent(_adaptive_cfg(0.125)).passed


def test_adaptive_target_rate_still_warns_above_and_below_the_budget():
    checker = ConfigHealthChecker()
    for rate in (0.5, 0.02):
        result = checker.check_acceleration_adaptive_target_rate_consistent(_adaptive_cfg(rate))
        assert result.passed is False and result.severity == "warning", rate


def test_adaptive_target_rate_without_acs_expects_the_nominal_rate():
    checker = ConfigHealthChecker()
    no_acs = _adaptive_cfg(0.195, center_fraction=0.0)
    assert checker.check_acceleration_adaptive_target_rate_consistent(no_acs).passed is False
    assert checker.check_acceleration_adaptive_target_rate_consistent(
        _adaptive_cfg(0.125, center_fraction=0.0)
    ).passed
