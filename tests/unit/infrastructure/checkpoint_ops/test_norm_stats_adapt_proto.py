"""SPEC-LIFECYCLE-001 F10: the study-baseline refusal prototype (strict xfail).

The operation form of ``norm_stats_adapt`` is gone: it is the ``spectra_tta`` weight objective of that
name, tested in ``test_weight_objectives.py`` and ``test_spectra_tta_strategy.py``.
"""

import subprocess
import sys
import textwrap

import pytest

from spectramr.infrastructure.checkpoint_ops._prototypes import norm_stats_adapt_proto as p


def test_norm_stats_adapt_is_a_weight_objective_not_a_checkpoint_operation():
    # Changed on purpose: was "nothing registers norm_stats_adapt"; the user ruled it a TTA weight objective.
    code = textwrap.dedent(
        """
        import sys
        import spectramr.infrastructure.checkpoint_ops as ops
        from spectramr.infrastructure.checkpoint_ops.registry import CHECKPOINT_OPS
        from spectramr.infrastructure.optimization.tto import WEIGHT_OBJECTIVES
        from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
        keys = TrainingStrategyFactory.STRATEGY_CLASS_PATHS
        print("norm_stats_adapt" in WEIGHT_OBJECTIVES, "norm_stats_adapt" in CHECKPOINT_OPS,
              any("norm_stats" in k for k in keys),
              any("norm_stats_adapt_proto" in m for m in sys.modules))
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True False False False"


@pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="SPEC-LIFECYCLE-001 F10")
def test_an_adaptation_study_without_the_norm_stat_baseline_arm_is_refused():
    study = [{"name": "tta_ssdu", "kind": "train"}, {"name": "lora_adapt", "kind": "train"}]
    with pytest.raises(p.MissingNormStatBaselineError, match="norm_stats_adapt"):
        p.require_norm_stat_baseline(study, model_has_running_stats=True)


@pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="SPEC-LIFECYCLE-001 F10")
def test_a_study_with_the_baseline_or_over_a_model_without_running_stats_passes():
    with_baseline = [
        {"name": "base", "kind": "train", "training": {"spectra_tta": {"objective": "norm_stats_adapt"}}}
    ]
    assert p.require_norm_stat_baseline(with_baseline, model_has_running_stats=True) is None
    assert p.require_norm_stat_baseline([], model_has_running_stats=False) is None
