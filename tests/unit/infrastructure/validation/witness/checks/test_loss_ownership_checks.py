"""Planted violations for ``image_losses_reach_the_objective`` (mrixfields review 2026-09-03)."""

from __future__ import annotations

from types import SimpleNamespace

from spectramr.infrastructure.validation.witness.checks import loss_ownership_checks as loc
from spectramr.infrastructure.validation.witness.registry import Severity, get_witness_registry
from spectramr.infrastructure.validation.witness.subject import WitnessSubject


class _ScoreMatching:
    """Owns its objective, computes no image loss, folds nothing (doob_bridge's shape)."""

    inline_losses = frozenset()
    folds_image_losses = False


class _InlineL1:
    inline_losses = frozenset({"l1"})
    folds_image_losses = False


class _Folder:
    inline_losses = frozenset({"l1"})
    folds_image_losses = True


class _Undeclared:
    pass


def _settings(names):
    return SimpleNamespace(
        losses=SimpleNamespace(image_losses=[{"name": n, "weight": 1.0} for n in names])
    )


def _subject(settings, strategy_cls, monkeypatch) -> WitnessSubject:
    monkeypatch.setattr(loc, "_resolve_strategy", lambda _s: strategy_cls)
    return WitnessSubject.for_audit(None, settings)


def test_a_decoy_l1_on_a_score_matching_strategy_is_an_error(monkeypatch) -> None:
    """Planted violation: 26 mrixfields arms on 2026-09-03."""
    verdict = loc.image_losses_reach_the_objective(
        _subject(_settings(["l1"]), _ScoreMatching, monkeypatch)
    )
    assert verdict.passed is False and verdict.severity is Severity.ERROR
    assert "['l1']" in verdict.message and "folds nothing" in verdict.message
    assert verdict.yaml_keys == (loc.KEY,)


def test_an_extra_entry_on_a_non_folding_inline_strategy_is_an_error(monkeypatch) -> None:
    """Planted violation: ``[l1, ssim]`` on a strategy that computes l1 and folds nothing."""
    verdict = loc.image_losses_reach_the_objective(
        _subject(_settings(["l1", "ssim"]), _InlineL1, monkeypatch)
    )
    assert verdict.passed is False and "['ssim']" in verdict.message


def test_an_unregistered_name_on_a_folder_is_an_error(monkeypatch) -> None:
    verdict = loc.image_losses_reach_the_objective(
        _subject(_settings(["l1", "no_such_loss_xyz"]), _Folder, monkeypatch)
    )
    assert verdict.passed is False and "no_such_loss_xyz" in verdict.message


def test_inline_and_folded_registered_entries_pass(monkeypatch) -> None:
    verdict = loc.image_losses_reach_the_objective(
        _subject(_settings(["l1", "hfen", "ms_ssim"]), _Folder, monkeypatch)
    )
    assert verdict.passed is True and "all 3 declared" in verdict.message


def test_an_inline_term_in_another_case_counts_as_inline(monkeypatch) -> None:
    verdict = loc.image_losses_reach_the_objective(
        _subject(_settings(["L1"]), _InlineL1, monkeypatch)
    )
    assert verdict.passed is True


def test_a_former_alias_of_an_inline_term_is_not_inline(monkeypatch) -> None:
    """``mae`` is no longer rewritten to ``l1``: the witness does not count it as inline."""
    verdict = loc.image_losses_reach_the_objective(
        _subject(_settings(["mae"]), _InlineL1, monkeypatch)
    )
    assert verdict.passed is False


def test_an_undeclared_strategy_is_reported_unverified_not_passed(monkeypatch) -> None:
    """Off the legacy baseline, an unverified strategy is an error."""
    verdict = loc.image_losses_reach_the_objective(
        _subject(_settings(["l1"]), _Undeclared, monkeypatch)
    )
    assert verdict.passed is False and verdict.severity is Severity.ERROR
    assert verdict.message.startswith("UNVERIFIED")


def test_an_undeclared_baseline_strategy_warns(monkeypatch) -> None:
    monkeypatch.setattr(loc, "UNDECLARED_OWNERSHIP_BASELINE", frozenset({"_Undeclared"}))
    verdict = loc.image_losses_reach_the_objective(
        _subject(_settings(["l1"]), _Undeclared, monkeypatch)
    )
    assert verdict.passed is False and verdict.severity is Severity.WARNING


def test_the_baseline_only_names_strategies_that_are_still_undeclared() -> None:
    """Shrink-only: a strategy that declares its ownership must leave the baseline."""
    from spectramr.infrastructure.training.strategies.loss_folding import (
        declared_inline_losses,
        list_folding,
    )
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    classes = {}
    for path in set(TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values()):
        module, name = path.rsplit(".", 1)
        classes[name] = getattr(__import__(module, fromlist=[name]), name)
    stale = sorted(
        n
        for n in loc.UNDECLARED_OWNERSHIP_BASELINE
        if n not in classes
        or (
            declared_inline_losses(classes[n]) is not None
            and None not in list_folding(classes[n]).values()
        )
    )
    assert not stale, f"declared now, remove from the baseline: {stale}"


def test_a_folded_loss_lists_declaration_answers_the_image_witness(monkeypatch) -> None:
    """Folding is read through list_folding, so folded_loss_lists alone declares it."""

    class _ListsOnly:
        inline_losses = frozenset()
        folded_loss_lists = frozenset({"image_losses"})

    verdict = loc.image_losses_reach_the_objective(
        _subject(_settings(["hfen"]), _ListsOnly, monkeypatch)
    )
    assert verdict.passed is True, verdict.message


def test_no_declared_losses_is_a_pass_without_resolving(monkeypatch) -> None:
    monkeypatch.setattr(loc, "_resolve_strategy", lambda _s: (_ for _ in ()).throw(AssertionError))
    verdict = loc.image_losses_reach_the_objective(WitnessSubject.for_audit(None, _settings([])))
    assert verdict.passed is True


def test_registered_on_the_ladder() -> None:
    spec = get_witness_registry().get("image_losses_reach_the_objective")
    assert spec is not None and spec.severity is Severity.ERROR


def test_a_registered_adversarial_regularizer_on_a_folding_strategy_is_dropped(monkeypatch) -> None:
    """Planted violation: ``r1_regularization`` is built, then skipped by the unified computer."""
    from spectramr.models.losses.computers.unified_diffusion_reconstruction import (
        ADVERSARIAL_REGULARIZATION_LOSSES,
    )

    assert "r1_regularization" in ADVERSARIAL_REGULARIZATION_LOSSES
    for name in sorted(ADVERSARIAL_REGULARIZATION_LOSSES):
        verdict = loc.image_losses_reach_the_objective(
            _subject(_settings(["l1", name]), _Folder, monkeypatch)
        )
        assert verdict.passed is False and f"['{name}']" in verdict.message


def test_a_registered_name_written_in_upper_case_reaches(monkeypatch) -> None:
    """``LossRegistry.create`` lowercases, so ``HFEN`` builds; the witness must agree."""
    verdict = loc.image_losses_reach_the_objective(
        _subject(_settings(["HFEN"]), _Folder, monkeypatch)
    )
    assert verdict.passed is True


def test_an_unregistered_name_in_mixed_case_still_errors(monkeypatch) -> None:
    verdict = loc.image_losses_reach_the_objective(
        _subject(_settings(["No_Such_Loss_XYZ"]), _Folder, monkeypatch)
    )
    assert verdict.passed is False and "No_Such_Loss_XYZ" in verdict.message


# ── domain lists: kspace_losses / complex_losses / latent_losses ─────────────


class _FoldsAll:
    inline_losses = frozenset()
    folds_image_losses = True
    folded_loss_lists = frozenset({"image_losses", "kspace_losses", "complex_losses"})


class _FoldsImageOnly:
    inline_losses = frozenset()
    folds_image_losses = True
    folded_loss_lists = frozenset({"image_losses"})


def _domain_settings(kspace=(), complex_=(), weight=1.0):
    def entries(names):
        return [{"name": n, "weight": weight} for n in names]

    return SimpleNamespace(
        losses=SimpleNamespace(
            image_losses=[], kspace_losses=entries(kspace), complex_losses=entries(complex_)
        )
    )


def _domain(settings, cls, monkeypatch):
    return loc.domain_losses_reach_the_objective(_subject(settings, cls, monkeypatch))


def test_a_folded_domain_list_reaches(monkeypatch) -> None:
    v = _domain(_domain_settings(kspace=["l1"]), _FoldsAll, monkeypatch)
    assert v.passed and "reach" in v.message


def test_a_dropped_domain_list_is_an_error(monkeypatch) -> None:
    v = _domain(_domain_settings(kspace=["l1"]), _FoldsImageOnly, monkeypatch)
    assert not v.passed and v.severity == Severity.ERROR and "kspace_losses: l1" in v.message


def test_an_undeclared_strategy_is_unverified_not_passed_silently(monkeypatch) -> None:
    v = _domain(_domain_settings(complex_=["l1"]), _ScoreMatching, monkeypatch)
    assert not v.passed and v.severity == Severity.ERROR and v.message.startswith("UNVERIFIED")


def test_a_zero_weight_entry_is_declared_off(monkeypatch) -> None:
    v = _domain(_domain_settings(kspace=["l1"], weight=0.0), _FoldsImageOnly, monkeypatch)
    assert v.passed and v.message.startswith("no ")


def test_the_domain_witness_is_registered() -> None:
    assert get_witness_registry().get("domain_losses_reach_the_objective") is not None


def test_a_domain_entry_written_in_upper_case_reaches(monkeypatch) -> None:
    """The domain lists resolve names through the same registry owner as image_losses."""
    v = _domain(_domain_settings(kspace=["HFEN"]), _FoldsAll, monkeypatch)
    assert v.passed, v.message


def test_graph_cold_diffusion_declares_its_folded_image_losses(monkeypatch) -> None:
    """It forwards env.losses to the unified computer and computes no term inline."""
    from spectramr.infrastructure.training.strategies.graph_cold_diffusion_strategy import (
        GraphColdDiffusionStrategy,
    )

    assert "GraphColdDiffusionStrategy" not in loc.UNDECLARED_OWNERSHIP_BASELINE
    verdict = loc.image_losses_reach_the_objective(
        _subject(_settings(["l2", "focal_frequency_radial"]), GraphColdDiffusionStrategy, monkeypatch)
    )
    assert verdict.passed is True, verdict.message
