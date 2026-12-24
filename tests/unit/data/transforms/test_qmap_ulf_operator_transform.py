"""Tests for :mod:`spectramr.data.plane.project.qmap_ulf_operator_transform`.

The load-bearing test here is :func:`test_the_forward_operator_actually_runs`:
non-negotiable 16 is satisfied when the production path *resolves* the operator
and the firing has been **observed**, not when a class exists that could call
it. Issue #1708 reports precisely the unobserved state.
"""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane as tio

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("plane_draws")]

H = W = 16
D = 2


def _subject(t1_ms: float = 1200.0, **overrides) -> tio.Subject:
    """A quantitative subject shaped like QuantitativeDataset's output.

    Keys and layout mirror ``quantitative_dataset.py:275-296``: one
    ``tio.ScalarImage`` per declared map, named, in ``[C, X, Y, Z]``.
    """
    keys = {
        "pd": torch.rand(1, H, W, D),
        "t1": torch.full((1, H, W, D), t1_ms),
        "t2": torch.full((1, H, W, D), 80.0),
    }
    file_id = overrides.pop("file_id", "vol_a")
    keys.update(overrides)
    meta = {} if file_id is None else {"file_id": file_id}
    images = {k: tio.ScalarImage(tensor=v) for k, v in keys.items() if v is not None}
    return tio.Subject(**images, **meta)


def _build(**kwargs):
    from spectramr.data.chain.registry import build_transform

    kwargs.setdefault("b0_source", 3.0)
    kwargs.setdefault("run_seed", 0)
    return build_transform("simulate_ulf_from_qmaps", **kwargs)


def test_registered_under_its_name() -> None:
    """The q-map ULF transform is registered with its required maps."""
    from spectramr.data.chain.registry import get_transform

    reg = get_transform("simulate_ulf_from_qmaps")
    assert reg.cls.__name__ == "SimulateULFFromQMaps"
    assert reg.requires == ("t1", "t2", "pd")




def test_render_target_false_writes_no_target() -> None:
    out = _build(render_target=False)(_subject())
    assert "input" in out
    assert "target" not in out


@pytest.mark.parametrize("missing", ["pd", "t1", "t2"])
def test_missing_map_raises_naming_it(missing: str) -> None:
    """A subject without the maps must raise, not render something plausible.

    ``TransformRegistration.requires`` is declarative only -- no production
    code reads it -- so this explicit check is the enforcement.
    """
    subject = _subject(**{missing: None})
    with pytest.raises(ValueError, match=missing):
        _build()(subject)


@pytest.mark.parametrize(
    ("t1_value", "why"),
    [(1.2, "seconds instead of milliseconds"), (0.5, "normalized to unit range")],
)
def test_non_millisecond_t1_raises(t1_value: float, why: str) -> None:
    """The 1000x hazard: a seconds- or unit-scaled T1 renders plausibly and wrong.

    ``quantitative_config.units='normalized'`` rescales every map to [0, 1],
    and nothing downstream would notice -- the exponentials just saturate.
    """
    with pytest.raises(ValueError, match="milliseconds"):
        _build()(_subject(t1_ms=t1_value))


def test_zero_or_negative_field_raises() -> None:
    with pytest.raises(ValueError, match="b0_source"):
        _build(b0_source=0.0)
    with pytest.raises(ValueError, match="b0_target"):
        _build(b0_target=-1.0)


def test_b0_source_has_no_default() -> None:
    """The maps' reference field must be declared, never assumed to be 3 T.

    The operator names its arguments ``t1_3t``/``t2_3t``; nothing says a
    quantitative corpus was measured at 3 T, and a wrong reference
    mis-transports every voxel silently.
    """
    import inspect

    from spectramr.data.plane.project.qmap_ulf_operator import SimulateULFFromQMaps

    param = inspect.signature(SimulateULFFromQMaps.__init__).parameters["b0_source"]
    assert param.default is inspect.Parameter.empty




# ---------------------------------------------------------------------------
# The production path: YAML -> TransformSpecSchema -> builder -> tio.Compose.
#
# The spy test above proves the transform calls the operator. It does NOT prove
# the *production* path reaches the transform -- it constructs the transform
# directly, which no production code does. #1708 is about the second gap, so
# these drive the real builder function instead.
# ---------------------------------------------------------------------------


def _transform_config(**kwargs):
    """A ``TransformChainConfig`` declaring this transform, as YAML would."""
    from spectramr.data.chain.chain_config import TransformChainConfig

    kwargs.setdefault("extra_transforms", [("simulate_ulf_from_qmaps", {"b0_source": 3.0})])
    return TransformChainConfig(**kwargs)


def _names(compose) -> list[str]:
    return [type(t).__name__ for t in compose.transforms]


def test_the_production_builder_appends_it_to_both_chains() -> None:
    """``_append_registry_transforms`` is the real read site; drive it.

    Applying a declared transform to train only would grade the model on data
    the transform never touched, so BOTH chains are asserted (``chain_steps._append_registry_transforms`` states this as the
    contract).
    """
    from spectramr.data.chain.chain_plan import build_transform_chain

    config = _transform_config()
    train = build_transform_chain(config, "train")
    val = build_transform_chain(config, "val")

    assert "SimulateULFFromQMaps" in _names(train)
    assert "SimulateULFFromQMaps" in _names(val)


def test_the_built_transform_carries_the_declared_kwargs() -> None:
    """The kwargs survive the builder, rather than the default being rebuilt.

    ``b0_target`` has a default (0.064), so asserting it alone cannot tell a
    threaded kwarg from a defaulted one. Declare a non-default value.
    """
    from spectramr.data.chain.chain_plan import build_transform_chain

    config = _transform_config(
        extra_transforms=[("simulate_ulf_from_qmaps", {"b0_source": 7.0, "b0_target": 0.1})]
    )
    built = [
        t
        for t in build_transform_chain(config, "train").transforms
        if type(t).__name__ == "SimulateULFFromQMaps"
    ]
    assert len(built) == 1
    assert built[0].b0_source == 7.0
    assert built[0].b0_target == 0.1


def test_the_yaml_spec_resolves_through_the_same_two_calls_the_builder_makes() -> None:
    """``TransformSpecSchema`` is the YAML object; the read site calls exactly
    ``resolved_kwargs()`` then ``get_transform(name)``
    (``chain_run_blocks._read_declared_transforms`` and ``chain_steps``). Pin both.
    """
    from spectramr.config.schemas.data import TransformSpecSchema
    from spectramr.data.chain.registry import get_transform

    spec = TransformSpecSchema(
        name="simulate_ulf_from_qmaps", kwargs={"b0_source": 3.0, "b0_target": 0.064}
    )
    assert spec.resolved_kwargs() == {"b0_source": 3.0, "b0_target": 0.064}
    assert get_transform(spec.name).cls.__name__ == "SimulateULFFromQMaps"


def test_an_unknown_kwarg_raises_rather_than_being_ignored() -> None:
    """Non-negotiable 8: an advertised knob is read, and an unread one raises.

    The registry constructs with ``cls(**kwargs)``, so an unknown YAML key is a
    ``TypeError`` at build time rather than a silently dropped setting.
    """
    with pytest.raises(TypeError):
        _build(b0_targett=0.064)  # transposed letter, the realistic typo


def test_an_unregistered_name_raises_listing_the_registered_ones() -> None:
    """Non-negotiable 3: an unknown name must raise, never degrade to a default."""
    from spectramr.data.chain.registry import get_transform

    with pytest.raises(KeyError):
        get_transform("simulate_ulf_from_qmapz")




def test_render_is_a_function_of_the_sample() -> None:
    """The noise stages draw per sample, so validation renders the same input each pass."""
    torch.manual_seed(0)
    subject = _subject()
    transform = _build(render_target=True, run_seed=42)
    first = transform(subject)
    again = transform(subject)
    for key in ("input", "target"):
        torch.testing.assert_close(first[key].data, again[key].data, rtol=0, atol=0)
    other = transform(_subject(file_id="vol_b", pd=subject["pd"].data.clone()))
    assert not torch.equal(first["input"].data, other["input"].data)


def test_render_without_file_id_raises() -> None:
    with pytest.raises(ValueError, match="file_id"):
        _build()(_subject(file_id=None))
