"""The framework wrappers take the model they wrap as a ``{type, params}`` node.

Planted per wrapper: the child is built from the node, a slot rule refuses a bad node (an
undeclared param, a forced channel, a flat spelling), and the channels follow the slot kind.
"""

from __future__ import annotations

import pytest
import torch

from spectramr.application.pipelines.pggs_pipeline import PGGSReconstructionPipeline
from spectramr.models.child_slots import child_default, child_slots
from spectramr.models.generators.adversarial_purification import AdversarialPurificationDiffusion
from spectramr.models.generators.reflexion_reconstruction import ReflexionReconstruction
from spectramr.models.generators.symbolic_regression_wrapper import SymbolicRegressionWrapper
from spectramr.models.generators.uncertainty_wrappers import EnhancedUncertaintyWrapper
from tests.utils.tiny_children import TinyStrict, register_tiny

_TINY = {"type": "_tiny_strict"}
_NODE = {"type": "_tiny_strict", "params": {"in_channels": 1, "out_channels": 1}}


@pytest.fixture(autouse=True)
def _tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    register_tiny(monkeypatch)


def test_the_uncertainty_base_defaults_its_channels_to_the_wrappers() -> None:
    base = EnhancedUncertaintyWrapper(base=_TINY, in_channels=3, out_channels=2).base_model
    assert isinstance(base, TinyStrict) and (base.conv.in_channels, base.conv.out_channels) == (
        3,
        2,
    )
    own = {"type": "_tiny_strict", "params": {"in_channels": 5}}
    assert (
        EnhancedUncertaintyWrapper(
            base=own, in_channels=3, out_channels=2
        ).base_model.conv.in_channels
        == 5
    )


@pytest.mark.parametrize("cls", [SymbolicRegressionWrapper, ReflexionReconstruction])
def test_the_wrapper_sets_the_base_channels_and_refuses_a_declared_one(cls: type) -> None:
    base = cls(base=_TINY, in_channels=3, out_channels=2).generator
    assert (base.conv.in_channels, base.conv.out_channels) == (3, 2)
    with pytest.raises(ValueError, match="is set by the parent"):
        cls(base={"type": "_tiny_strict", "params": {"in_channels": 5}}, in_channels=3)


def test_the_purification_base_takes_only_what_its_node_declares() -> None:
    node = {"type": "_tiny_strict", "params": {"in_channels": 3, "out_channels": 2}}
    base = AdversarialPurificationDiffusion(base=node).diffusion
    assert (base.conv.in_channels, base.conv.out_channels) == (3, 2)
    with pytest.raises(ValueError, match=r"requires \['in_channels', 'out_channels'\]"):
        AdversarialPurificationDiffusion(base=_TINY)
    assert not child_slots(AdversarialPurificationDiffusion)["base"].swept
    assert child_default(AdversarialPurificationDiffusion, "base").type == (
        "conditional_diffusion_generator"
    )


@pytest.mark.parametrize(
    "build",
    [
        lambda n: EnhancedUncertaintyWrapper(base=n),
        lambda n: SymbolicRegressionWrapper(base=n),
        lambda n: ReflexionReconstruction(base=n),
        lambda n: AdversarialPurificationDiffusion(base=n),
    ],
    ids=["uncertainty", "symbolic", "reflexion", "purification"],
)
@pytest.mark.parametrize(
    ("node", "match"),
    [
        ({"type": "_tiny_strict", "params": {"nope": 1}}, "declares no parameter 'nope'"),
        ({"type": "no_such_model"}, "is not a registered"),
        ("standard_unet", r"must be \{type, params\}"),
    ],
)
def test_a_node_the_slot_refuses_raises(build, node: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        build(node)


def test_the_pggs_pipeline_builds_both_children_from_nodes_and_lpd_is_optional() -> None:
    cpu = torch.device("cpu")
    pipeline = PGGSReconstructionPipeline(pags=_NODE, lpd=_NODE, device=cpu)
    assert isinstance(pipeline.medgs_model, TinyStrict) and isinstance(
        pipeline.lpd_model, TinyStrict
    )
    alone = PGGSReconstructionPipeline(pags=_NODE, device=cpu)
    assert alone.lpd_model is None
