"""Tests for the shared builder-image-loss folding SSOT (loss_folding.py)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.config.schemas.loss import LossComponentConfig
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.loss_folding import (
    declared_loss_weights,
    declares_inline_objective,
    fold_weights,
)
from spectramr.infrastructure.training.strategies.loss_folding_apply import (
    declared_loss_roles,
    fold_builder_image_losses,
    fold_source_role_losses,
    unpaired_source_terms,
)
from spectramr.models.losses.mind_ssc_loss import MINDSSCLoss
from spectramr.models.losses.spectral_band_split_loss import SpectralBandSplitLoss
from spectramr.models.losses.weights import build_loss_weight_table
from tests.utils.weight_table_stub import weight_table


def _cfg(entries):
    return SimpleNamespace(
        losses=SimpleNamespace(
            image_losses=[{"name": n, "weight": w} for n, w in entries],
            kspace_losses=[],
            complex_losses=[],
        )
    )


_table = weight_table


def test_declared_loss_weights_reads_entries() -> None:
    w = declared_loss_weights(_cfg([("l1", 1.0), ("hfen", 0.2), ("ms_ssim", 0.1)]))
    assert w == {"l1": 1.0, "hfen": 0.2, "ms_ssim": 0.1}


def test_declared_loss_weights_empty_when_no_losses() -> None:
    assert declared_loss_weights(SimpleNamespace()) == {}


def test_fold_returns_none_when_no_env_losses() -> None:
    comp: dict[str, torch.Tensor] = {}
    assert (
        fold_builder_image_losses(
            {}, _table({}), {}, torch.rand(1, 1, 4, 4), torch.rand(1, 1, 4, 4), comp, iteration=0
        )
        is None
    )


def test_fold_skips_inline_fidelity_terms() -> None:
    """l1/l2/mse are computed inline by the strategy; the fold must skip them so the
    ubiquitous ``[{l1, 1.0}]`` placeholder never double-counts."""
    pred, target = torch.rand(1, 1, 4, 4), torch.rand(1, 1, 4, 4)
    env = {"l1": nn.L1Loss(), "hfen": nn.L1Loss()}
    comp: dict[str, torch.Tensor] = {}
    table = _table({"l1": 1.0, "hfen": 0.5})
    out = fold_builder_image_losses(env, table, {}, pred, target, comp, iteration=0)
    assert out is not None
    assert "loss_hfen" in comp and "loss_l1" not in comp  # l1 skipped


def test_fold_scheduled_overrides_declared() -> None:
    """The curriculum override supersedes the static declared weight."""
    pred, target = torch.rand(1, 1, 4, 4), torch.rand(1, 1, 4, 4)
    env = {"hfen": nn.L1Loss()}
    base_comp: dict[str, torch.Tensor] = {}
    table = _table({"hfen": 0.5})
    base = fold_builder_image_losses(env, table, {}, pred, target, base_comp, iteration=0)
    hi_comp: dict[str, torch.Tensor] = {}
    hi = fold_builder_image_losses(env, table, {"hfen": 2.0}, pred, target, hi_comp, iteration=0)
    assert base is not None and hi is not None
    # same raw loss, 4x the weight (2.0 vs 0.5)
    assert float(hi) == float(base) * 4.0


def test_fold_zero_weight_is_skipped() -> None:
    pred, target = torch.rand(1, 1, 4, 4), torch.rand(1, 1, 4, 4)
    env = {"hfen": nn.L1Loss()}
    comp: dict[str, torch.Tensor] = {}
    table = _table({"hfen": 0.0})
    assert fold_builder_image_losses(env, table, {}, pred, target, comp, iteration=0) is None


def test_fold_refuses_an_undeclared_term() -> None:
    """A module with no declared weight is an added term, not a 1.0 default."""
    with pytest.raises(ValueError, match="does not declare"):
        fold_weights(["hfen"], frozenset({"l1"}), _table({}), {}, 0)


def test_fold_refuses_case_twins() -> None:
    """``L1`` and ``l1`` are one term; folding both would count it twice."""
    with pytest.raises(ValueError, match="twice"):
        fold_weights(["L1", "l1"], frozenset(), _table({"l1": 1.0}), {}, 0)


def test_fold_zero_valued_dict_loss_not_replaced() -> None:
    """A dict loss whose 'loss' is exactly 0.0 must fold as 0, not the first diagnostic
    entry (the falsy-zero `or` bug)."""

    class _ZeroDictLoss(nn.Module):
        def forward(self, pred, target):  # noqa: ARG002
            return {"psnr": torch.tensor(40.0), "loss": torch.tensor(0.0)}

    env = {"hfen": _ZeroDictLoss()}
    comp: dict = {}
    out = fold_builder_image_losses(
        env,
        _table({"hfen": 1.0}),
        {},
        torch.rand(1, 1, 4, 4),
        torch.rand(1, 1, 4, 4),
        comp,
        iteration=0,
    )
    assert float(comp["loss_hfen"]) == 0.0
    assert out is not None and float(out) == 0.0


def test_scheduled_overrides_reads_loop_state() -> None:
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.loss_folding import (
        scheduled_overrides,
    )

    obj = SimpleNamespace(loop_state=SimpleNamespace(loss_weight_overrides={"a": 2.0}))
    assert scheduled_overrides(obj) == {"a": 2.0}
    assert scheduled_overrides(SimpleNamespace()) == {}


# ------------------------------------------------------- per-strategy inline_managed
# A strategy that computes a REGISTERED loss inline must be able to declare that loss
# on `losses.image_losses` — that is the only surface LossScheduleController can
# resolve a curriculum rule's base weight from — without the fold applying the module
# a second time. `field_cocycle_anyfield` crashed mid-run for want of that declaration.


def test_inline_managed_with_widens_the_default_skip_set() -> None:
    from spectramr.infrastructure.training.strategies.loss_folding import (
        inline_managed_with,
    )

    widened = inline_managed_with("cocycle_consistency")
    assert {"l1", "l2", "cocycle_consistency"} <= widened
    # The default is unchanged when nothing extra is declared.
    assert inline_managed_with() == inline_managed_with()
    assert "cocycle_consistency" not in inline_managed_with()


def test_fold_skips_a_strategy_declared_inline_term() -> None:
    from spectramr.infrastructure.training.strategies.loss_folding import (
        inline_managed_with,
    )

    class _Const(nn.Module):
        def forward(self, pred, target):  # noqa: D102
            return torch.tensor(1.0)

    pred, target = torch.rand(1, 1, 4, 4), torch.rand(1, 1, 4, 4)
    env = {"cocycle_consistency": _Const(), "hfen": _Const()}
    declared = _table({"cocycle_consistency": 0.1, "hfen": 0.2})

    comp: dict[str, torch.Tensor] = {}
    both = fold_builder_image_losses(env, declared, {}, pred, target, comp, iteration=0)
    assert float(both) == pytest.approx(0.3)  # 0.1 + 0.2, the double-count

    comp = {}
    only_hfen = fold_builder_image_losses(
        env,
        declared,
        {},
        pred,
        target,
        comp,
        inline_managed=inline_managed_with("cocycle_consistency"),
        iteration=0,
    )
    assert float(only_hfen) == pytest.approx(0.2)
    assert "loss_cocycle_consistency" not in comp  # skipped, not folded


def test_declaring_an_inline_term_makes_its_weight_resolvable() -> None:
    """The point of the declaration: the schedule controller can now find a base."""
    from spectramr.models.losses.weights import build_loss_weight_table

    table = build_loss_weight_table(_cfg([("l1", 1.0), ("cocycle_consistency", 0.1)]).losses)
    assert table.weight("cocycle_consistency", iteration=1_000_000) == pytest.approx(0.1)


# --- declares_inline_objective: the pairing LossBuilder.validate() rests on -----------


@pytest.mark.parametrize(
    ("inline", "folds", "expected"),
    [
        (frozenset(), False, True),  # owns its objective, folds nothing
        (frozenset({"l1"}), False, True),  # a non-empty declaration is ownership too
        (frozenset(), True, False),  # folds the builder's modules -- it needs them
        (None, False, False),  # half-declared: never says what it computes
        (None, None, False),  # silent
        (frozenset(), None, False),  # half-declared the other way
    ],
    ids=["empty-nofold", "named-nofold", "empty-folds", "nofold-only", "silent", "inline-only"],
)
def test_declares_inline_objective_truth_table(inline, folds, expected) -> None:
    """Both declarations are tri-state and ``None`` is falsy, so the predicate must test
    ``is False`` rather than ``not folds`` -- the ``nofold-only`` and ``inline-only`` rows
    are what separate the two spellings."""
    from spectramr.infrastructure.training.strategies.loss_folding import (
        declares_inline_objective,
    )

    cls = type("_Probe", (), {"inline_losses": inline, "folds_image_losses": folds})
    assert declares_inline_objective(cls) is expected


def test_the_bases_own_none_is_not_a_declaration() -> None:
    """``BaseTrainingStrategy`` sets both ClassVars to ``None`` in its own ``__dict__``.
    A subclass that declares nothing must still read as undeclared, or every strategy in
    the tree would inherit the exemption."""
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
    from spectramr.infrastructure.training.strategies.loss_folding import (
        declares_inline_objective,
    )

    silent = type("_SilentStrategy", (BaseTrainingStrategy,), {})
    assert declares_inline_objective(silent) is False


def _unpaired_cfg(image_losses: list[dict]) -> TrainingSettings:
    return TrainingSettings(
        data={"loader": {"batch_size": 2}},
        model={"model_type": "cyclegan_generator", "in_channels": 1, "out_channels": 1},
        optimization={"optimizer": {"learning_rate": 2e-4}},
        logging={},
        losses={
            "gan": {"lambda_cycle": 10.0, "lambda_identity": 0.5},
            "image_losses": image_losses,
            "policy": {"output_domain": "image"},
        },
    )


class _RecordingLoss(nn.Module):
    """Records the second argument it is called with."""

    def forward(self, pred: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        self.seen = other
        return (pred - other).abs().mean()


def test_role_is_read_and_defaults_to_target() -> None:
    cfg = _unpaired_cfg(
        [{"name": "mind_ssc", "weight": 1.0, "role": "source"}, {"name": "l1", "weight": 1.0}]
    )
    assert declared_loss_roles(cfg) == {"mind_ssc": "source", "l1": "target"}


def test_unknown_role_is_rejected_at_schema() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        LossComponentConfig(name="mind_ssc", role="both")


def test_source_role_loss_is_called_with_the_source() -> None:
    rec = _RecordingLoss()
    pred, src, tgt = torch.rand(2, 1, 8, 8), torch.rand(2, 1, 8, 8), torch.rand(2, 1, 8, 8)
    extra, comps = fold_source_role_losses(
        {"rec": rec}, {"rec": "source"}, _table({"rec": 2.0}), {}, pred, src, iteration=0
    )
    assert torch.equal(rec.seen, src)
    assert not torch.equal(rec.seen, tgt)
    assert extra is not None and "loss_rec" in comps
    assert torch.allclose(extra, 2.0 * comps["loss_rec"])


def test_band_split_source_term_uses_its_low_band_total() -> None:
    band = SpectralBandSplitLoss(lambda_low=1.0, lambda_high=0.0)
    pred, src = torch.rand(1, 1, 16, 16), torch.rand(1, 1, 16, 16)
    extra, comps = fold_source_role_losses(
        {"spectral_band_split": band},
        {"spectral_band_split": "source"},
        _table({"spectral_band_split": 1.0}),
        {},
        pred,
        src,
        iteration=0,
    )
    expected = band(pred, src)["spectral_total"]
    assert torch.allclose(comps["loss_spectral_band_split"], expected)
    assert torch.allclose(extra, expected)


def test_target_role_image_loss_refused_under_unpaired_owner() -> None:
    owner = SimpleNamespace(
        config=_unpaired_cfg([{"name": "mind_ssc", "weight": 1.0}]),
        env=SimpleNamespace(losses={"mind_ssc": MINDSSCLoss()}),
    )
    pred, src = torch.rand(1, 1, 16, 16), torch.rand(1, 1, 16, 16)
    with pytest.raises(ValueError, match="role 'target'"):
        unpaired_source_terms(owner, pred, src)


def test_empty_stack_is_design_only_where_declared() -> None:
    from spectramr.infrastructure.training.strategies.diffusion import (
        DiffusionTrainingStrategy,
    )
    from spectramr.infrastructure.training.strategies.flow_matching_strategy import (
        FlowMatchingStrategy,
    )
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    assert declares_inline_objective(FlowMatchingStrategy)
    assert not declares_inline_objective(ReconstructionTrainingStrategy)
    assert not declares_inline_objective(DiffusionTrainingStrategy)


# ------------------------------------------- one owner for the inline set (fold == witness)
def _strategy_classes() -> list[type]:
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    seen: dict[type, None] = {}
    for path in TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values():
        module, name = path.rsplit(".", 1)
        seen.setdefault(getattr(__import__(module, fromlist=[name]), name), None)
    return list(seen)


def _runtime_skip_set(cls: type, monkeypatch: pytest.MonkeyPatch) -> frozenset[str] | None:
    """The ``inline_managed`` set the class's own ``_apply_builder_image_losses`` hands the fold."""
    from spectramr.infrastructure.training.strategies import reconstruction
    from spectramr.infrastructure.training.strategies.diffusion import schedule_binding

    captured: list[frozenset[str]] = []

    def _capture(*args, inline_managed=None, **kwargs):
        captured.append(inline_managed)

    for mod in (reconstruction, schedule_binding):
        monkeypatch.setattr(mod, "fold_builder_image_losses", _capture)
    monkeypatch.setattr(schedule_binding, "declared_loss_roles", lambda config: {"l1": "target"})
    s = object.__new__(cls)
    s.loop_state = LoopState()
    object.__setattr__(s, "env", SimpleNamespace(losses={"l1": nn.L1Loss()}))
    object.__setattr__(s, "config", None)
    s._apply_builder_image_losses(torch.zeros(1), torch.zeros(1), {})
    return captured[0] if captured else None


def test_the_witness_reads_the_skip_set_the_fold_applies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Differential over every strategy: the witness's inline set IS the fold's skip set.

    Red before the one-owner fix: 34 reconstruction subclasses folded with ``{l1, l2}``
    while the witness read the base's empty declaration, so MRS/PhaseContrast/Perfusion
    dropped a declared ``l1`` with a clean audit.
    """
    from spectramr.infrastructure.training.strategies.loss_folding import declared_inline_losses

    mismatched = []
    checked = 0
    for cls in _strategy_classes():
        if not hasattr(cls, "_apply_builder_image_losses"):
            continue
        with monkeypatch.context() as mp:
            runtime = _runtime_skip_set(cls, mp)
        checked += 1
        if runtime != declared_inline_losses(cls):
            mismatched.append((cls.__name__, runtime, declared_inline_losses(cls)))
    assert checked > 80
    assert not mismatched, mismatched


def _fold_through(cls: type, names: dict[str, nn.Module]) -> dict[str, torch.Tensor]:
    s = object.__new__(cls)
    s.loop_state = LoopState()
    object.__setattr__(s, "env", SimpleNamespace(losses=names))
    object.__setattr__(s, "_loss_weight_table", _table(dict.fromkeys(names, 1.0)))
    comp: dict[str, torch.Tensor] = {}
    s._apply_builder_image_losses(torch.ones(1, 1, 4, 4), torch.zeros(1, 1, 4, 4), comp)
    return comp


def test_a_declared_l1_reaches_the_mrs_objective() -> None:
    """Planted case: MRS computes no L1 inline, so a declared ``l1`` must fold, not be skipped."""
    from spectramr.infrastructure.training.strategies.mrs_quantification_strategy import (
        MRSQuantificationStrategy,
    )
    from spectramr.infrastructure.validation.witness.checks.loss_ownership_checks import (
        loss_ownership_defect,
    )

    comp = _fold_through(MRSQuantificationStrategy, {"l1": nn.L1Loss()})
    assert float(comp["loss_l1"]) == pytest.approx(1.0)
    assert loss_ownership_defect(["l1"], MRSQuantificationStrategy) == (None, True)


def test_the_hypernetwork_inline_l1_is_not_folded_twice() -> None:
    from spectramr.infrastructure.training.strategies.hypernetwork_strategy import (
        AcquisitionHypernetworkStrategy,
    )

    comp = _fold_through(AcquisitionHypernetworkStrategy, {"l1": nn.L1Loss(), "l2": nn.MSELoss()})
    assert "loss_l1" not in comp
    assert float(comp["loss_l2"]) == pytest.approx(1.0)


# ── per-list folding declarations ─────────────────────────────────────────────


class _DeclaresAll:
    folds_image_losses = True
    folded_loss_lists = frozenset({"image_losses", "kspace_losses"})

    def _compute_losses_impl(self):  # the code the declaration describes
        return None


class _InheritsUntouched(_DeclaresAll):
    pass


class _OverridesWithoutDeclaring(_DeclaresAll):
    def _compute_losses_impl(self):
        return None


def test_a_declaration_is_inherited_only_by_classes_that_keep_its_code() -> None:
    from spectramr.infrastructure.training.strategies.loss_folding import list_folding

    assert list_folding(_InheritsUntouched)["kspace_losses"] is True
    assert list_folding(_InheritsUntouched)["complex_losses"] is False
    assert list_folding(_OverridesWithoutDeclaring)["kspace_losses"] is None


def test_an_unknown_list_or_a_contradiction_raises() -> None:
    from spectramr.infrastructure.training.strategies.loss_folding import (
        declared_folded_loss_lists,
    )

    class _Typo:
        folded_loss_lists = frozenset({"kspace_loss"})

    class _Contradicts:
        folds_image_losses = False
        folded_loss_lists = frozenset({"image_losses"})

    with pytest.raises(ValueError, match="unknown lists"):
        declared_folded_loss_lists(_Typo)
    with pytest.raises(ValueError, match="must agree"):
        declared_folded_loss_lists(_Contradicts)


def test_the_image_rule_is_the_general_rule_on_one_list() -> None:
    from spectramr.infrastructure.training.strategies.loss_folding import (
        unreachable_image_losses,
        unreachable_losses,
    )

    names, inline = ["l1", "ssim", "nope"], frozenset({"l1"})
    registered = {"l1", "ssim"}.__contains__
    lost, unverified = unreachable_losses(
        [("image_losses", n) for n in names], inline, {"image_losses": False}, registered
    )
    assert unreachable_image_losses(names, inline, False, registered) == [n for _, n in lost]
    assert unverified == [] and [n for _, n in lost] == ["ssim", "nope"]


# ── the warm-up gate: the fold and the loss computers resolve one weight ──────────


def _gated_strategy(iteration: int, window: int = 100):
    """MRS (computes no inline term) folding a warm-up-gated ``perceptual`` at 0.1."""
    from spectramr.infrastructure.training.strategies.mrs_quantification_strategy import (
        MRSQuantificationStrategy,
    )

    losses = SimpleNamespace(
        image_losses=[{"name": "perceptual", "weight": 0.1}],
        reconstruction=SimpleNamespace(warmup_iterations=window, warmup_losses=None),
    )
    s = object.__new__(MRSQuantificationStrategy)
    object.__setattr__(s, "config", SimpleNamespace(losses=losses))
    object.__setattr__(s, "env", SimpleNamespace(losses={"perceptual": nn.L1Loss()}))
    object.__setattr__(
        s, "loop_state", SimpleNamespace(iteration=iteration, loss_weight_overrides={})
    )
    return s


@pytest.mark.parametrize(("iteration", "expected"), [(0, None), (99, None), (100, 0.1)])
def test_a_warmup_gated_folded_loss_waits_for_the_window(iteration, expected) -> None:
    """Red before the fold called resolve_loss_weight: the folded term ran at 0.1 from step 0
    while the same term inside a loss computer was held at 0.0 for the window."""
    s = _gated_strategy(iteration)
    comp: dict[str, torch.Tensor] = {}
    out = s._apply_builder_image_losses(torch.ones(1, 1, 4, 4), torch.zeros(1, 1, 4, 4), comp)
    if expected is None:
        assert out is None and "loss_perceptual" not in comp
    else:
        assert float(out) == pytest.approx(expected)


def test_a_schedule_supersedes_the_warmup_gate_in_the_fold() -> None:
    s = _gated_strategy(0)
    s.loop_state.loss_weight_overrides = {"perceptual": 0.5}
    comp: dict[str, torch.Tensor] = {}
    out = s._apply_builder_image_losses(torch.ones(1, 1, 4, 4), torch.zeros(1, 1, 4, 4), comp)
    assert float(out) == pytest.approx(0.5)


#: The first three fold a warm-up-gated term (2026-11-19 corpus scan): CycleBloch its
#: ``adversarial`` composite, stochastic interpolants (empty inline set) its ``l1``. The
#: other two reach their gated ``perceptual`` through a loss computer, so the agreement there
#: is what a fold of the same terms would apply.
_CHARACTERISED_ARMS = (
    "experiments/inprogress/pillars/exp_pillar_04_control_bloch_fixed.yaml",
    "experiments/inprogress/bloch_cycle/experiment_42_bloch_cycles.yaml",
    "experiments/inprogress/promoted/exp_promoted_stochastic_interpolants.yaml",
    "experiments/inprogress/kspace_filling/experiment_11_kspace_cold_diffusion_perceptual.yaml",
    "experiments/validated/experiment_88_zero_shot_transfer.yaml",
)


_GATED_ARMS = _CHARACTERISED_ARMS[:3]


@pytest.mark.parametrize("arm", _CHARACTERISED_ARMS)
def test_the_fold_and_a_computer_agree_on_every_name_and_iteration(arm: str) -> None:
    from pathlib import Path

    from spectramr.infrastructure.training.strategies.loss_folding import (
        _INLINE_MANAGED,
        declared_inline_losses,
    )
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
    from spectramr.models.losses.build_set import declared_build_set
    from spectramr.models.losses.computers.base import BaseLossComputer

    root = Path(__file__).resolve().parents[5]
    cfg = TrainingSettings.from_yaml(root / arm)
    cls = TrainingStrategyFactory().get_strategy_class(cfg)
    inline = declared_inline_losses(cls)
    inline = _INLINE_MANAGED if inline is None else inline
    table = build_loss_weight_table(cfg.losses)
    names = [n for n in declared_build_set(cfg.losses) if n not in inline]
    computer = SimpleNamespace(_weight_table=table, scheduled_weights=None)
    window = table.warmup_iterations
    for it in sorted({0, max(window - 1, 0), window, 10 * window + 1}):
        expected = {}
        for n in names:
            w = BaseLossComputer._get_loss_weight(computer, n, iteration=it)
            if w:
                expected[n] = w
        assert dict(fold_weights(names, inline, table, {}, it)) == expected, (arm, it)
    if arm in _GATED_ARMS:
        assert fold_weights(names, inline, table, {}, 0) != fold_weights(names, inline, table, {}, window)


@pytest.mark.parametrize(
    ("target", "expected"),
    [("alternate_repetition", {"masked_kspace_l2"}), ("input", {"measurement_consistency"})],
)
def test_ei_computes_masked_l2_inline_only_under_the_alternate_repetition_anchor(target, expected):
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.equivariant_imaging_strategy import (
        EquivariantImagingStrategy,
    )
    from spectramr.infrastructure.training.strategies.loss_folding import (
        inline_losses_for,
        list_folding,
    )

    ei = SimpleNamespace(measurement_target=target, robust_correction=False)
    settings = SimpleNamespace(training=SimpleNamespace(equivariant_imaging=ei))
    assert inline_losses_for(EquivariantImagingStrategy, settings) == expected
    assert list_folding(EquivariantImagingStrategy)["kspace_losses"] is False
