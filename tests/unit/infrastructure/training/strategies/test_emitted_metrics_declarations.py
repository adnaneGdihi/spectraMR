"""Each strategy whose ``validation_step`` writes its own keys declares exactly those keys.

The keys are read from the source: string keys of dict literals, ``d["k"] = ...``
assignments, and tuples iterated by a key comprehension. That reads every
``validation_step`` here without building a model. An f-string key cannot be
read statically, so each class lists its templates and a new one turns the
test red. Producers whose keys reach validation under a prefix (PINN's loss
dict, the multi-acquisition probes) are read the same way or called on small
tensors.
"""

from __future__ import annotations

import ast
import inspect
import textwrap

import pytest
import torch

from spectramr.core.metrics.validation_names import UNIVERSAL_VALIDATION_KEYS
from spectramr.infrastructure.training.strategies.b0_mapping_strategy import B0MappingStrategy
from spectramr.infrastructure.training.strategies.disentangled_diffusion_strategy import (
    DisentangledDiffusionStrategy,
)
from spectramr.infrastructure.training.strategies.guided_sr_strategy import (
    GuidedSuperResolutionStrategy,
)
from spectramr.infrastructure.training.strategies.ib_active_acquisition_strategy import (
    POLICY_ROLLOUTS,
    IBActiveAcquisitionStrategy,
)
from spectramr.infrastructure.training.strategies.multi_acquisition_strategy import (
    ConcreteMultiAcquisitionStrategy,
)
from spectramr.infrastructure.training.strategies.multi_echo_b0_fit_strategy import (
    MultiEchoB0FitStrategy,
)
from spectramr.infrastructure.training.strategies.pinn_strategy import (
    ConcretePINNSensitivityStrategy,
)
from spectramr.infrastructure.training.strategies.pipeline_strategy import MultiTrainingStrategy
from spectramr.infrastructure.training.strategies.pmps_strategies import PairedSynthesisStrategy
from spectramr.infrastructure.training.strategies.trajectory_recon_strategy import (
    TrajectoryReconstructionStrategy,
)
from spectramr.infrastructure.training.strategies.tto_strategy import ConcreteTTOStrategy
from spectramr.infrastructure.training.strategies.volumetric import TRELLISTrainingStrategy


def _function_node(fn) -> ast.FunctionDef:
    tree = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(fn))))
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))


def written_keys(fn, also: tuple[str, ...] = ()) -> tuple[set[str], set[str]]:
    """``(literal keys, f-string key templates)`` written into a dict the function returns.

    ``also`` names a dict the function publishes some other way (an attribute).
    """
    literal: set[str] = set()
    templates: set[str] = set()

    def take(node: ast.AST | None) -> None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            literal.add(node.value)
        elif isinstance(node, ast.JoinedStr):
            templates.add(ast.unparse(node))

    def take_dict(node: ast.AST | None) -> None:
        if isinstance(node, ast.Dict):
            for key in node.keys:
                take(key)
        elif isinstance(node, ast.DictComp):
            take(node.key)
            if isinstance(node.key, ast.Name):
                for gen in node.generators:
                    if isinstance(gen.iter, ast.Tuple):
                        for elt in gen.iter.elts:
                            take(elt)

    func = _function_node(fn)
    nodes = list(ast.walk(func))
    # Only the dicts that are returned, by value or through the name they are bound to.
    returned = {
        n.value.id for n in nodes if isinstance(n, ast.Return) and isinstance(n.value, ast.Name)
    } | set(also)
    for node in nodes:
        if isinstance(node, ast.Return):
            take_dict(node.value)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id in returned:
                    take_dict(node.value)
                elif (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and target.value.id in returned
                ):
                    take(target.slice)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "update"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in returned
        ):
            for arg in node.args:
                take_dict(arg.body if isinstance(arg, ast.IfExp) else arg)
    return literal, templates


def _bare(keys) -> set[str]:
    return {str(k).removeprefix("val_") for k in keys}


def declared(cls) -> set[str]:
    return _bare(cls.capabilities.emitted_metrics)


UNIVERSAL = _bare(UNIVERSAL_VALIDATION_KEYS)

#: class -> f-string templates its validation_step may write. A template is either
#: covered by the declaration below (``EXPANDED``) or follows the config/registry.
TEMPLATES = {
    B0MappingStrategy: set(),
    ConcreteTTOStrategy: set(),
    TrajectoryReconstructionStrategy: set(),
    TRELLISTrainingStrategy: set(),
    GuidedSuperResolutionStrategy: set(),
    MultiEchoB0FitStrategy: set(),
    DisentangledDiffusionStrategy: set(),
    PairedSynthesisStrategy: set(),
    ConcretePINNSensitivityStrategy: {"f'val_{k}'"},
    MultiTrainingStrategy: {"f'val_{loss_key}'", "f'val_{metric_name}'", "f'val_{key}_l1'"},
    IBActiveAcquisitionStrategy: {
        "f\"val_{k.removeprefix('val_')}\"",
        "f'val_{policy}_psnr_gain'",
    },
    ConcreteMultiAcquisitionStrategy: {"f'val_{k}'"},
}

#: Keys a template above expands to that the class declares.
EXPANDED = {
    IBActiveAcquisitionStrategy: {f"{p}_psnr_gain" for p in POLICY_ROLLOUTS},
    # The step's columns; TestBatchDimCollapse in test_pinn_strategy_audit_2026_06 runs one.
    ConcretePINNSensitivityStrategy: {
        "g_total_loss", "dc_loss", "pde_loss", "norm_loss", "tv_loss", "lambda_pde"
    },
}

#: Keys produced outside validation_step and written under ``val_``.
PRODUCERS = {
    TrajectoryReconstructionStrategy: [(TrajectoryReconstructionStrategy._score_trajectory, ())],
    ConcreteMultiAcquisitionStrategy: [
        (ConcreteMultiAcquisitionStrategy._measure_psf, ()),
        # Cached as self._last_band_spectrum, which validation_step reports.
        (ConcreteMultiAcquisitionStrategy._band_probe, ("spectrum",)),
        (ConcreteMultiAcquisitionStrategy._calibrate_conformal, ()),
    ],
}


def static_keys(cls) -> tuple[set[str], set[str]]:
    literal, templates = written_keys(cls.validation_step)
    for producer, also in PRODUCERS.get(cls, ()):
        extra, _ = written_keys(producer, also)
        literal |= extra
    return _bare(literal), templates


@pytest.mark.parametrize("cls", list(TEMPLATES), ids=lambda c: c.__name__)
def test_every_literal_key_written_is_declared(cls):
    literal, _ = static_keys(cls)
    assert literal - UNIVERSAL <= declared(cls)


@pytest.mark.parametrize("cls", list(TEMPLATES), ids=lambda c: c.__name__)
def test_fstring_keys_are_the_known_templates(cls):
    _, templates = written_keys(cls.validation_step)
    assert templates == TEMPLATES[cls]


@pytest.mark.parametrize(
    "cls",
    [c for c in TEMPLATES if c is not ConcreteMultiAcquisitionStrategy],
    ids=lambda c: c.__name__,
)
def test_declared_is_exactly_what_is_written(cls):
    literal, _ = static_keys(cls)
    assert declared(cls) == (literal | EXPANDED.get(cls, set())) - UNIVERSAL


def test_multi_acquisition_declares_its_probe_and_agreement_keys():
    from spectramr.core.metrics.anchor_conformal import CoverageReport
    from spectramr.core.metrics.quantitative.qmri_agreement import qmri_agreement_metrics
    from spectramr.core.metrics.super_nyquist_fidelity import SuperNyquistFidelity

    cls = ConcreteMultiAcquisitionStrategy
    field = torch.rand(2, 1, 32, 32)
    agreement = set(qmri_agreement_metrics(field, field + 0.1))
    snf = SuperNyquistFidelity(sr_scale=2)
    spectrum = {k for k in snf.spectrum(field, field) if "_band_" not in k}
    report = CoverageReport(
        nominal=0.9,
        tolerance=0.05,
        counts=torch.ones(2),
        coverage=torch.ones(2),
        passed=torch.ones(2, dtype=torch.bool),
    )
    conformal = {k for k in report.as_dict() if not k[-1].isdigit()}
    literal, _ = static_keys(cls)
    written = literal | agreement | spectrum | conformal
    assert declared(cls) == written - UNIVERSAL


# Planted violations: the collector must see a written-but-undeclared key and a
# declared-but-unwritten one, or the tests above prove nothing.
class _Caps:
    def __init__(self, keys):
        self.emitted_metrics = frozenset(keys)


class _Planted:
    capabilities = _Caps({"val_declared_only"})

    def validation_step(self, input_batch, target_batch, **kwargs):
        out = {"val_written_only": 1.0}
        out["val_loss"] = 0.0
        return out


def test_planted_undeclared_key_is_caught():
    literal = _bare(written_keys(_Planted.validation_step)[0])
    assert not (literal - UNIVERSAL <= declared(_Planted))
    assert "written_only" in literal - UNIVERSAL - declared(_Planted)


def test_planted_declared_but_unwritten_key_is_caught():
    literal = _bare(written_keys(_Planted.validation_step)[0])
    assert declared(_Planted) != literal - UNIVERSAL
    assert "declared_only" in declared(_Planted) - literal


def test_planted_new_fstring_key_is_caught():
    class _Dyn:
        def validation_step(self, input_batch, target_batch, **kwargs):
            name = "x"
            return {f"val_{name}_new": 1.0}

    assert written_keys(_Dyn.validation_step)[1] == {"f'val_{name}_new'"}
