"""The reader classes of the vf family name what they read: no `**kwargs`, the declared defaults."""

import inspect

import pytest

from spectramr.models.generators.vf_field_generators import GraphCutUnwrapGenerator
from spectramr.models.generators.vf_kspace_operators import (
    MarkerGRAPPAConvolution,
    MTFDeApodizationOperator,
)
from spectramr.models.generators.vf_reconstruction_generators import (
    NeuralComplexSumGenerator,
    WienerUNetGenerator,
)

READERS = {
    GraphCutUnwrapGenerator: {"use_marker": True},
    MTFDeApodizationOperator: {"use_marker": True},
    MarkerGRAPPAConvolution: {"use_marker": True},
    NeuralComplexSumGenerator: {"use_marker": True},
    WienerUNetGenerator: {"use_marker": True},
}


@pytest.mark.parametrize(("cls", "defaults"), READERS.items())
def test_reader_names_its_parameters_and_keeps_its_defaults(cls, defaults):
    params = inspect.signature(cls.__init__).parameters
    assert all(p.kind is not p.VAR_KEYWORD for p in params.values())
    for name, default in defaults.items():
        assert params[name].default == default, name
