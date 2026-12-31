"""A declared data-consistency flag reaches something that applies it, and switching it off where
something would apply it is a listed decision.

``physics.data_consistency.enabled`` has two kinds of consumer at training time: a generator that
builds a DC operator from the forwarded ``use_dc`` / ``dc_method`` kwargs, and a strategy that runs
DC outside the generator (``applies_data_consistency_itself``). A bulk edit that reads only the
first kind switches live DC off without an error, so both directions are pinned over the corpus,
for every strategy family.
"""

from __future__ import annotations

import functools
import inspect
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch.nn as nn

from tests.utils.corpus import tracked_yamls

_REPO = Path(__file__).resolve().parents[3]
_EXPERIMENTS = _REPO / "experiments"
_STRATEGIES = _REPO / "src" / "spectramr" / "infrastructure" / "training" / "strategies"

# What a generator that owns DC mentions: the forwarded kwargs, the attribute the strategy reuses,
# or a DC layer class.
_GENERATOR_DC_TOKENS = re.compile(r"\buse_dc\b|\bdc_method\b|\bdc_layer\b|DataConsistency")

# Strategy classes that apply the declared DC themselves, with the config-level condition that
# mirrors their ``applies_data_consistency_itself``. A subclass inherits its nearest entry.
_STRATEGY_DC_PATHS = {
    "PhysicsDrivenTrainingStrategy": lambda model_kwargs: (
        model_kwargs.get("node_source") == "trajectory"
    ),
    # The score-SDE engine samples a VE-SDE generator under the declared DC.
    "DiffusionTrainingStrategy": lambda model_kwargs: isinstance(model_kwargs.get("sde_type"), str),
    "ComplexKspaceDiffusionStrategy": lambda model_kwargs: True,
}


def strategy_dc_path(mro_names: tuple[str, ...], model_kwargs: dict) -> bool:
    """Whether the nearest strategy class with a DC path applies it for these model kwargs."""
    for name in mro_names:
        if name in _STRATEGY_DC_PATHS:
            return bool(_STRATEGY_DC_PATHS[name](model_kwargs))
    return False


# Arms that switch DC off although their generator or strategy would apply it. Adding a name here
# is the declaration that the arm is meant to train without the operator.
_DELIBERATELY_WITHOUT_DC = frozenset(
    {
        "active/experiment_48_rectified_flow_latents_instaflow.yaml",
        "inprogress/10_paradigms/exp_01_control_unconditional.yaml",
        "inprogress/10_paradigms/exp_01_rectified_flow.yaml",
        "inprogress/conformal/exp_conformal_calibration_kspace.yaml",
        "inprogress/conformal/exp_pac_bayes_certificate.yaml",
        "inprogress/conformal/exp_pathology_recall_certificate.yaml",
        "inprogress/conformal/exp_validation_badge.yaml",
        "inprogress/diffusion/experiment_48_rectified_flow_latents_instaflow.yaml",
        "inprogress/dummy/dummy_latent_diffusion.yaml",
        "inprogress/kspace_filling/nc_graph/experiment_43_nc_control_gridded.yaml",
        "inprogress/kspace_filling_fastmri_brain/nc_graph/"
        "fastmri_brain_experiment_43_nc_control_gridded.yaml",
        "inprogress/kspace_filling_fastmri_knee/nc_graph/"
        "fastmri_knee_experiment_43_nc_control_gridded.yaml",
        "inprogress/multi_contrast/exp_kspace_cross_attention.yaml",
        "inprogress/pillars/exp_pillar_02_control_kspace_mask.yaml",
        "inprogress/pillars/exp_pillar_02_control_no_focal.yaml",
        "inprogress/pillars/exp_pillar_02_rician_cold_diffusion.yaml",
        # The unrolled network applies its own data consistency, or the solver in its place.
        "inprogress/change_sensitivity/earlier_given_m4raw_r4.yaml",
        "inprogress/change_sensitivity/earlier_given_two_m4raw_r4.yaml",
        "inprogress/change_sensitivity/earlier_given_unchanged_m4raw_r4.yaml",
        "inprogress/change_sensitivity/earlier_none_m4raw_r4.yaml",
        "inprogress/reconstruction/solver_seats_cg_sense_front_m4raw_r2.yaml",
        "inprogress/reconstruction/solver_seats_cg_sense_slot_learned_m4raw_r2.yaml",
        "inprogress/reconstruction/solver_seats_cg_sense_slot_m4raw_r2.yaml",
        "inprogress/reconstruction/solver_seats_grappa_fill_m4raw_r2.yaml",
        "inprogress/reconstruction/solver_seats_network_m4raw_r2.yaml",
        "inprogress/reconstruction/solver_seats_nlinv_maps_m4raw_r2.yaml",
        "inprogress/scanner_twin/scanner_twin_abdomen.yaml",
        "inprogress/scanner_twin/scanner_twin_averages.yaml",
        "inprogress/scanner_twin/scanner_twin_cest_unrolled.yaml",
        "inprogress/scanner_twin/scanner_twin_cest_unrolled_joint.yaml",
        "inprogress/scanner_twin/scanner_twin_curve_m4raw.yaml",
        "inprogress/scanner_twin/scanner_twin_curve_real0.yaml",
        "inprogress/scanner_twin/scanner_twin_curve_real100.yaml",
        "inprogress/scanner_twin/scanner_twin_curve_real25.yaml",
        "inprogress/scanner_twin/scanner_twin_heart.yaml",
        "inprogress/scanner_twin/scanner_twin_heart_flow.yaml",
        "inprogress/scanner_twin/scanner_twin_heart_gate.yaml",
        "inprogress/scanner_twin/scanner_twin_heldout_scanner.yaml",
        "inprogress/scanner_twin/scanner_twin_inserted_lesions.yaml",
        "inprogress/scanner_twin/scanner_twin_layout_cambridge.yaml",
        "inprogress/scanner_twin/scanner_twin_layout_zenodo.yaml",
        "inprogress/scanner_twin/scanner_twin_measured_adaptive.yaml",
        "inprogress/scanner_twin/scanner_twin_measured_uniform.yaml",
        "inprogress/scanner_twin/scanner_twin_mixed_m4raw.yaml",
        "inprogress/scanner_twin/scanner_twin_mixed_m4raw_one_scale.yaml",
        "inprogress/scanner_twin/scanner_twin_prostate.yaml",
        "inprogress/scanner_twin/scanner_twin_scan_frozen_fastmri.yaml",
        "inprogress/scanner_twin/scanner_twin_scan_labels_m4raw.yaml",
        "inprogress/scanner_twin/scanner_twin_unrolled_adaptive.yaml",
        "inprogress/scanner_twin/scanner_twin_unrolled_uniform.yaml",
        "inprogress/self_supervised/ei_unrolled_m4raw_r4.yaml",
        "inprogress/self_supervised/robust_ssdu_m4raw_r4.yaml",
        "inprogress/self_supervised/robust_ssdu_selfcal_m4raw_r4.yaml",
        "inprogress/self_supervised/robust_ssdu_selfcal_res_ldc_m4raw_r4.yaml",
        "inprogress/self_supervised/ssdu_l2_m4raw_r4.yaml",
        "inprogress/self_supervised/ssdu_l2_res_ldc_m4raw_r4.yaml",
        "inprogress/self_supervised/ssdu_m4raw_r4.yaml",
        "inprogress/self_supervised/ssdu_res_ldc_m4raw_r4.yaml",
        "inprogress/self_supervised/supervised_bound_unrolled_m4raw_r4.yaml",
        "inprogress/unpaired_ulf/exp_up_01_paired_kspace_cold_diffusion.yaml",
        "inprogress/unpaired_ulf/exp_up_01_paired_kspace_cold_diffusion_seed43.yaml",
        "inprogress/unpaired_ulf/exp_up_01_paired_kspace_cold_diffusion_seed44.yaml",
    }
)


@dataclass(frozen=True)
class ArmFacts:
    """What decides whether an arm's DC declaration is consumed."""

    name: str
    enabled: bool
    family: str
    generator_owns_dc: bool
    strategy_applies_dc: bool

    @property
    def consumed(self) -> bool:
        return self.generator_owns_dc or self.strategy_applies_dc


def unconsumed_declarations(facts: list[ArmFacts]) -> list[str]:
    """Arms of any strategy family that enable DC with nothing to apply it."""
    return sorted(f.name for f in facts if f.enabled and not f.consumed)


def disabled_on_a_live_path(facts: list[ArmFacts]) -> set[str]:
    """Arms that disable DC although their generator or strategy would apply it."""
    return {f.name for f in facts if not f.enabled and f.consumed}


def _class_mentions_dc(cls: type) -> bool:
    for klass in cls.__mro__:
        if klass in (object, nn.Module) or klass.__module__.startswith("torch"):
            continue
        try:
            source = inspect.getsource(klass)
        except (OSError, TypeError):
            continue
        if _GENERATOR_DC_TOKENS.search(source):
            return True
    return False


@functools.lru_cache(maxsize=1)
def _corpus_facts() -> tuple[ArmFacts, ...]:
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
    from spectramr.models.construction.lookup import generator_class
    from spectramr.models.init_registry import populate_model_registry

    populate_model_registry()
    factory = TrainingStrategyFactory()
    owns: dict[str, bool] = {}
    facts = []
    logging.disable(logging.CRITICAL)
    try:
        for tree in ("active", "inprogress"):
            for path in tracked_yamls(_EXPERIMENTS / tree):
                try:
                    config = TrainingSettings.from_yaml(path)
                    strategy = factory.get_strategy_class(config)
                except Exception:  # an arm that does not load declares nothing to a run
                    continue
                dc = getattr(config.physics, "data_consistency", None)
                if dc is None:
                    continue
                model_type = str(config.model.model_type)
                if model_type not in owns:
                    generator = generator_class(model_type)
                    owns[model_type] = generator is not None and _class_mentions_dc(generator)
                mro = tuple(k.__name__ for k in strategy.__mro__)
                facts.append(
                    ArmFacts(
                        name=str(path.relative_to(_EXPERIMENTS)),
                        enabled=bool(dc.enabled),
                        family=_family(mro),
                        generator_owns_dc=owns[model_type],
                        strategy_applies_dc=strategy_dc_path(
                            mro, dict(config.model.model_kwargs or {})
                        ),
                    )
                )
    finally:
        logging.disable(logging.NOTSET)
    return tuple(facts)


_FAMILIES = ("reconstruction", "diffusion", "vae", "gan", "cycle_bloch", "other")


def _family(mro_names: tuple[str, ...]) -> str:
    """The strategy family an arm trains under, from its strategy's class hierarchy."""
    for marker, family in (
        ("ReconstructionTrainingStrategy", "reconstruction"),
        ("DiffusionTrainingStrategy", "diffusion"),
        ("VAETrainingStrategy", "vae"),
        ("GANTrainingStrategy", "gan"),
        ("CycleBlochStrategy", "cycle_bloch"),
    ):
        if marker in mro_names:
            return family
    return "other"


def _arm(**overrides) -> ArmFacts:
    base: dict[str, Any] = {
        "name": "planted.yaml",
        "enabled": True,
        "family": "reconstruction",
        "generator_owns_dc": False,
        "strategy_applies_dc": False,
    }
    return ArmFacts(**{**base, **overrides})


@pytest.mark.parametrize("family", _FAMILIES)
def test_a_planted_unconsumed_declaration_is_flagged(family):
    assert unconsumed_declarations([_arm(family=family)]) == ["planted.yaml"]


@pytest.mark.parametrize(
    ("mro", "model_kwargs", "applies"),
    [
        (("PhysicsDrivenTrainingStrategy", "ReconstructionTrainingStrategy"), {}, False),
        (("PhysicsDrivenTrainingStrategy",), {"node_source": "trajectory"}, True),
        (("DiffusionTrainingStrategy",), {}, False),
        (("DiffusionTrainingStrategy",), {"sde_type": "vesde"}, True),
        (("EDMTrainingStrategy", "DiffusionTrainingStrategy"), {"sde_type": "vesde"}, True),
        (("ComplexKspaceDiffusionStrategy", "DiffusionTrainingStrategy"), {}, True),
        (("VAETrainingStrategy", "BaseTrainingStrategy"), {"sde_type": "vesde"}, False),
        (("GANTrainingStrategy", "BaseTrainingStrategy"), {}, False),
        (("CycleBlochStrategy", "BaseTrainingStrategy"), {}, False),
    ],
)
def test_a_strategy_dc_path_follows_the_nearest_declaring_class(mro, model_kwargs, applies):
    assert strategy_dc_path(mro, model_kwargs) is applies


@pytest.mark.parametrize("consumer", ["generator_owns_dc", "strategy_applies_dc"])
def test_either_consumer_clears_the_declaration(consumer):
    assert unconsumed_declarations([_arm(**{consumer: True})]) == []


@pytest.mark.parametrize("consumer", ["generator_owns_dc", "strategy_applies_dc"])
def test_a_planted_switch_off_on_a_live_path_is_flagged(consumer):
    assert disabled_on_a_live_path([_arm(enabled=False, **{consumer: True})]) == {"planted.yaml"}


def test_a_switch_off_with_no_consumer_is_not_flagged():
    assert disabled_on_a_live_path([_arm(enabled=False)]) == set()


def test_every_strategy_level_dc_path_is_known_to_this_guard():
    """A strategy that starts applying DC itself must be added to ``_STRATEGY_DC_PATHS``."""
    declaring = set()
    for path in _STRATEGIES.rglob("*.py"):
        source = path.read_text()
        if "applies_data_consistency_itself" not in source:
            continue
        for match in re.finditer(r"^class (\w+)\(", source, flags=re.MULTILINE):
            body = source[match.start() :].split("\nclass ", 1)[0]
            # Defined in the class, or bound in its body from a module of the split package.
            if re.search(
                r"^\s+(def applies_data_consistency_itself\b|applies_data_consistency_itself\s*=)",
                body,
                flags=re.MULTILINE,
            ):
                declaring.add(match.group(1))
    assert declaring == set(_STRATEGY_DC_PATHS)


def test_every_enabled_arm_has_a_consumer():
    facts = list(_corpus_facts())
    enabled = [f for f in facts if f.enabled]
    assert sum(f.family == "reconstruction" for f in enabled) >= 10
    assert sum(f.family == "diffusion" for f in enabled) >= 300
    assert unconsumed_declarations(facts) == []


def test_the_cold_diffusion_cohort_is_recognised_as_a_generator_consumer():
    """The k-space cold-diffusion generator builds its DC layer from the forwarded kwargs."""
    cohort = [
        f for f in _corpus_facts() if f.enabled and f.family == "diffusion" and f.generator_owns_dc
    ]
    assert len(cohort) >= 300


def test_the_strategy_side_diffusion_consumers_keep_their_declared_dc():
    """Arms whose DC runs in the strategy: the score-SDE engine and the complex k-space prior."""
    by_name = {f.name: f for f in _corpus_facts()}
    for name in (
        "inprogress/diffusion/experiment_47_complex_valued_latent_diffusion.yaml",
        "inprogress/diffusion/experiment_72_score_based_diffusion_sde.yaml",
        "inprogress/diffusion/experiment_96_sde_diffusion.yaml",
    ):
        assert by_name[name].enabled and by_name[name].strategy_applies_dc


def test_switching_dc_off_on_a_live_path_is_a_listed_decision():
    found = disabled_on_a_live_path(list(_corpus_facts()))
    assert found - _DELIBERATELY_WITHOUT_DC == set(), "unlisted arm trains without its DC"
    assert _DELIBERATELY_WITHOUT_DC - found == set(), "stale entries; delete them"


def test_the_trajectory_node_arms_keep_their_declared_dc():
    """The two arms #3711 switched off while the off-grid path applied their DC."""
    by_name = {f.name: f for f in _corpus_facts()}
    for name in (
        "inprogress/graph_networks/experiment_42_non_cartesian_nufft_reconstruction.yaml",
        "inprogress/graph_networks/experiment_42c_gat_reconstruction.yaml",
    ):
        assert by_name[name].enabled and by_name[name].strategy_applies_dc
