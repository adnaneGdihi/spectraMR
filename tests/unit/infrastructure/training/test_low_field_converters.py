"""Converters by name: each builds, and what does not fit the weights is refused by name."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import pytest
import torch

from spectramr.config.schemas.training.learned_step import LEARNED_CONVERTERS
from spectramr.infrastructure.checkpointing.frozen import record_path, write_training_record
from spectramr.infrastructure.physics.low_field.protocols import low_field_protocol
from spectramr.infrastructure.training.low_field_converters import CONVERTERS, build_converter
from spectramr.models.init_registry import populate_model_registry
from spectramr.models.registry import get_model_class
from tests.fixtures.frozen_checkpoint import write_checkpoint

PROTOCOL = low_field_protocol("hyperfine_rc8_axial")
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One untrained network per converter, saved with a T1w record."""
    populate_model_registry()
    folder, out = tmp_path_factory.mktemp("weights"), {}
    for name, preset in LEARNED_CONVERTERS.items():
        model = get_model_class(preset["model"])(**preset["model_kwargs"])
        out[name] = write_checkpoint(folder / f"{name}.pt", model)
        write_training_record(
            out[name], "d", ["p1"], converter=name, contrast="T1w", protocol=PROTOCOL.name
        )
    return out


def _build(name, path, contrasts=("T1w",), protocol=PROTOCOL, **settings):
    given = {contrasts[0]: {"checkpoint": str(path), **settings}}
    return build_converter(name, protocol, contrasts, given, CPU)


def test_the_five_names():
    assert set(CONVERTERS) == {"physics", "histogram", "gan", "diffusion", "unrolled"}
    assert build_converter("physics", PROTOCOL, ["T1w"], {}, CPU) is None


@pytest.mark.parametrize("name", sorted(LEARNED_CONVERTERS))
def test_a_trained_converter_needs_a_name_and_a_checkpoint_only(trained, name):
    step = _build(name, trained[name])["T1w"]
    out = step(torch.rand(1, 32, 32), seed=1, brain=None)
    assert out.shape == (1, 32, 32) and torch.isfinite(out).all()
    stamp = step.stamp()
    assert (stamp["converter"], stamp["contrast"]) == (name, "T1w")
    assert stamp["protocol"] == PROTOCOL.name and len(stamp["sha256"]) == 64


def test_the_wrong_contrast_protocol_or_converter_is_refused(trained):
    gan = trained["gan"]
    with pytest.raises(ValueError, match="for contrast 'T1w', not 'T2w'"):
        _build("gan", gan, ("T2w",))
    with pytest.raises(ValueError, match="for protocol 'hyperfine_rc8_axial', not 'other'"):
        _build("gan", gan, protocol=replace(PROTOCOL, name="other"))
    with pytest.raises(ValueError, match="trained as converter 'gan'"):
        _build("unrolled", gan)
    with pytest.raises(ValueError, match="trained as contrast 'T1w'"):
        _build("gan", gan, contrast="T2w")


def test_what_is_missing_or_unknown_is_refused(trained):
    with pytest.raises(ValueError, match="unknown converter 'magic'"):
        build_converter("magic", PROTOCOL, ["T1w"], {}, CPU)
    with pytest.raises(ValueError, match=r"missing \['T2w'\]"):
        _build("gan", trained["gan"], ("T1w", "T2w"))
    for name in ("physics", "histogram"):
        with pytest.raises(ValueError, match="has no weights"):
            _build(name, trained["gan"])


def test_weights_without_a_record_must_say_what_they_are_for(trained, tmp_path):
    path = tmp_path / "w.pt"
    path.write_bytes(trained["gan"].read_bytes())
    assert not record_path(path).exists()
    with pytest.raises(FileNotFoundError, match="no record"):
        _build("gan", path)
    with pytest.raises(ValueError, match="does not say which contrast"):
        _build("gan", path, training_people="unknown")
    said = {"T1w": {"checkpoint": str(path), "training_people": "unknown", "contrast": "T1w",
                    "protocol": PROTOCOL.name}}  # fmt: skip
    (step,) = cast(dict, build_converter("gan", PROTOCOL, ["T1w"], said, CPU)).values()
    assert step.stamp()["training_people"] == "unknown"
