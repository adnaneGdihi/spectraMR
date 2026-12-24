"""Physics-module predicate and census (SPEC-LIFECYCLE-001 X5, prototype).

The marker, the predicate, the name set and the census (every listed class declares the marker
in its own body). Planted violation: an unfrozen physics layer must stay in the checked set.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from typing import ClassVar

import pytest
import torch
from torch import nn

from spectramr.models.physics_modules import (
    PHYSICS_MARKER,
    is_physics_module,
    physics_parameter_names,
)

_P = "spectramr.infrastructure.physics."
_G = "spectramr.models.generators."
# (module, class) of every nn.Module that applies or builds the acquisition physics.
# Excluded on purpose: losses (MultiFieldDataConsistency), generators and networks that
# merely match the name (DCSRNGenerator, DCNavigatorExtractor, SE3EquivariantDCNavigator,
# CoilSensitivityNetwork, LearnedEPIForwardOperator) and the vf_* motion/field operators.
CENSUS: tuple[tuple[str, str], ...] = (
    (_P + "data_consistency", "NoiseSimulatingDataConsistency"),
    (_P + "data_consistency", "AdaptiveDataConsistency"),
    (_P + "data_consistency", "SimpleDataConsistency"),
    (_P + "data_consistency", "HardDataConsistency"),
    (_P + "data_consistency", "SoftDataConsistency"),
    (_P + "data_consistency", "NoiseAdaptiveDataConsistency"),
    (_P + "data_consistency", "NoiseAdjustedDataConsistency"),
    (_P + "data_consistency", "TargetAwareFSDC"),
    (_P + "data_consistency", "ConformalDataConsistency"),
    (_P + "data_consistency_layer", "MaskedReplacementDataConsistency"),
    (_P + "integration", "OperatorProjectionDataConsistency"),
    (_P + "nufft_process_dc", "NUFFTSampleDataConsistency"),
    (_P + "proximal_dc", "ProximalDCStep"),
    (_P + "whitened_guard_dc", "WhitenedGuardDataConsistency"),
    (_P + "wiener_gain_dc", "WienerGainDataConsistency"),
    (_P + "virtual_coil_dc", "VirtualCoilDataConsistency"),
    (_P + "forward_operator", "MultiCoilDataConsistency"),
    (_P + "kan_data_consistency", "KANAdaptiveDataConsistency"),
    (_P + "nufft_data_consistency", "NonCartesianDataConsistency"),
    (_P + "vf_operators", "MarkerKSpaceDCProjection"),
    ("spectramr.models.diffusion.diffusion_reconstruction", "DataConsistency"),
    ("spectramr.models.meta_learning.meta_varnet", "DataConsistency"),
    (_G + "vf_reconstruction_generators", "_CGDataConsistency"),
    (_G + "vf_reconstruction_generators", "_HardDCLayer"),
    (_P + "forward_operator", "MultiCoilForwardOperator"),
    (_P + "nufft_ops", "NUFFTForwardModel"),
    (_P + "m4_operator", "Operator_A_m4"),
    (_P + "ulf_forward_operator", "DifferentiableULFForwardOperator"),
    (_P + "nufft.time_segmented_nufft", "TimeSegmentedNUFFT"),
    (_P + "nufft.multi_coil_time_segmented", "MultiCoilTimeSegmentedNUFFT"),
    (_P + "sense", "SENSESubspaceProjector"),
    (_P + "integration", "CoilSensitivityEstimator"),
)


class _Physics(nn.Module):
    IS_PHYSICS_MODULE: ClassVar[bool] = True

    def __init__(self) -> None:
        super().__init__()
        self.maps = nn.Parameter(torch.ones(2, 3))
        self.register_buffer("mask", torch.ones(3))


class _Plain(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2))


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _Plain()
        self.dc = _Physics()


def _resolve(entry: tuple[str, str]) -> type:
    return getattr(importlib.import_module(entry[0]), entry[1])


def test_marker_name_is_the_class_attribute_toy_classes_declare() -> None:
    assert PHYSICS_MARKER == "IS_PHYSICS_MODULE"
    assert _Physics.__dict__[PHYSICS_MARKER] is True
    assert PHYSICS_MARKER not in _Plain.__dict__


def test_declaration_pulls_in_no_extras_beyond_torch() -> None:
    code = (
        "import sys, spectramr.models.physics_modules;"
        "print(sorted({'monai', 'torchio', 'h5py'} & set(sys.modules)))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_census_has_no_duplicates() -> None:
    assert len(set(CENSUS)) == len(CENSUS)


@pytest.mark.parametrize("entry", CENSUS, ids=[f"{m.rsplit('.', 1)[-1]}.{c}" for m, c in CENSUS])
def test_census_entry_resolves_to_an_nn_module_class(entry: tuple[str, str]) -> None:
    assert issubclass(_resolve(entry), nn.Module)


def test_every_candidate_physics_class_carries_the_marker() -> None:
    """Passes once each listed class declares the marker in its own body (not inherited)."""
    untagged = [c for m, c in CENSUS if PHYSICS_MARKER not in vars(_resolve((m, c)))]
    assert not untagged, f"{len(untagged)} untagged: {untagged}"


def test_marked_class_is_physics_and_unmarked_is_not() -> None:
    assert is_physics_module(_Physics()) is True
    assert is_physics_module(_Plain()) is False


def test_physics_parameter_names_are_dotted_names_of_a_nested_model() -> None:
    assert set(physics_parameter_names(_Net())) == {"dc.maps", "dc.mask"}


def test_unfrozen_physics_layer_stays_in_the_checked_set() -> None:
    """Ruling 6a.2 deleted ``frozen_parameter_names``: requires_grad must not shrink the set."""
    net = _Net()
    net.dc.maps.requires_grad_(True)
    assert "dc.maps" in physics_parameter_names(net)
