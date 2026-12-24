"""The pe_gap rule stamp: every build records its rule, the column rule included; a checkpoint
fitted to another plane is refused, and one with no stamp loads only under a declared rule."""

import pytest
import torch

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.blocks.kspace_geometry_encoding import nearest_known_column_distance
from spectramr.models.generators import kspace_cold_diffusion_generator as kcd
from spectramr.models.generators.kspace_cold_diffusion.init_stages import backbone as backbone_stage
from spectramr.models.generators.kspace_cold_diffusion.init_stages import sampling_stamps
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
    backbone_kwargs_defects,
)
from spectramr.models.generators.kspace_geometry_stamp import (
    GEOMETRY_RULE_KEY,
    PE_GAP_RULE_KNOB,
    pe_gap_rule,
)
from spectramr.models.generators.kspace_horizon_stamp import HORIZON_KEY
from spectramr.models.generators.kspace_legacy_declaration import LEGACY_MARKERS_KNOB

_COLUMN = {"acceleration_type": "equispaced", "mask_direction": "x"}
_ROW = {"acceleration_type": "equispaced", "mask_direction": "y"}
_RADIAL = {"acceleration_type": "radial"}


def _gen(acceleration: dict, **extra) -> kcd.KSpaceColdDiffusionGenerator:
    torch.manual_seed(0)
    return kcd.KSpaceColdDiffusionGenerator(
        in_channels=2,
        out_channels=2,
        base_channels=8,
        num_layers=2,
        backbone={"type": "complex_unet"},
        force_pure_kspace=True,
        timesteps=8,
        sampling_steps=8,
        attention_type="none",
        acceleration_config=acceleration,
        **extra,
    )


def _pre_stamp_gen(monkeypatch, acceleration: dict) -> kcd.KSpaceColdDiffusionGenerator:
    """The generator as the build before the stamp existed constructs it."""
    seen = []
    with monkeypatch.context() as m:
        m.setattr(sampling_stamps, "watch_geometry_rule", lambda module: seen.append("watch"))
        m.setattr(backbone_stage, "stamp_geometry_rule", lambda *a, **k: seen.append("stamp"))
        model = _gen(acceleration)
    assert seen == ["watch", "stamp"], "the stage modules never called the patched stamp hooks"
    return model


def test_the_rule_table():
    planes = ("support", "pe_gap")
    assert pe_gap_rule(planes, -1) == 1
    assert pe_gap_rule(planes, -2) == 2
    assert pe_gap_rule(planes, None) == 3
    assert pe_gap_rule(("support",), None) == 1


@pytest.mark.parametrize(("acceleration", "code"), [(_RADIAL, 3), (_ROW, 2), (_COLUMN, 1)])
def test_a_changed_family_carries_the_stamp_and_reloads_its_own_checkpoint(acceleration, code):
    state = _gen(acceleration).state_dict()
    assert int(state[GEOMETRY_RULE_KEY]) == code
    _gen(acceleration).load_state_dict(state, strict=True)


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("acceleration", [_RADIAL, _ROW, _COLUMN])
def test_an_unstamped_checkpoint_is_refused_naming_the_setting(acceleration, strict):
    state = _gen(acceleration).state_dict()
    del state[GEOMETRY_RULE_KEY]
    with pytest.raises(
        ConfigurationError,
        match=rf"no geometry_rule marker.*before that marker existed.*{LEGACY_MARKERS_KNOB}",
    ):
        _gen(acceleration).load_state_dict(state, strict=strict)


@pytest.mark.parametrize(
    ("acceleration", "rule"), [(_RADIAL, "city_block"), (_ROW, "row"), (_COLUMN, "column")]
)
def test_an_unstamped_checkpoint_loads_strictly_under_the_matching_declaration(acceleration, rule):
    state = _gen(acceleration).state_dict()
    del state[GEOMETRY_RULE_KEY]
    model = _gen(acceleration, **{LEGACY_MARKERS_KNOB: {"geometry_rule": rule}})
    model.load_state_dict(state, strict=True)


def test_an_unstamped_checkpoint_is_refused_under_a_mismatching_declaration():
    state = _gen(_RADIAL).state_dict()
    del state[GEOMETRY_RULE_KEY]
    model = _gen(_RADIAL, **{LEGACY_MARKERS_KNOB: {"geometry_rule": "column"}})
    with pytest.raises(ConfigurationError, match=r"column gap over W.*2-D city-block"):
        model.load_state_dict(state, strict=True)


def test_a_stamp_wins_over_a_contradicting_declaration():
    model = _gen(_RADIAL, **{LEGACY_MARKERS_KNOB: {"geometry_rule": "column"}})
    model.load_state_dict(_gen(_RADIAL).state_dict(), strict=True)


def test_a_prefixed_unstamped_checkpoint_is_refused_and_a_declared_one_loads():
    outer = torch.nn.ModuleDict({"net": _gen(_RADIAL)})
    state = outer.state_dict()
    del state[f"net.{GEOMETRY_RULE_KEY}"]
    with pytest.raises(ConfigurationError, match="no geometry_rule marker"):
        outer.load_state_dict(state)
    declared = torch.nn.ModuleDict(
        {"net": _gen(_RADIAL, **{LEGACY_MARKERS_KNOB: {"geometry_rule": "city_block"}})}
    )
    declared.load_state_dict(state, strict=True)


def test_the_geometry_verdict_comes_before_the_ladder_hint():
    """A pre-stamp checkpoint lacks both stamps; declaring the ladder would not save it."""
    state = _gen(_RADIAL).state_dict()
    del state[GEOMETRY_RULE_KEY], state[HORIZON_KEY]
    with pytest.raises(ConfigurationError, match="no geometry_rule marker"):
        _gen(_RADIAL).load_state_dict(state)


def test_a_stamped_checkpoint_is_refused_by_a_column_model():
    with pytest.raises(ConfigurationError, match=r"2-D city-block.*this build computes the column"):
        _gen(_COLUMN).load_state_dict(_gen(_RADIAL).state_dict(), strict=False)


def test_without_a_pe_gap_plane_the_column_rule_is_stamped():
    model = _gen(_RADIAL, kspace_geometry_planes=["support", "acquired"])
    assert int(model.state_dict()[GEOMETRY_RULE_KEY]) == 1


def test_a_column_model_gains_exactly_the_rule_buffer(monkeypatch):
    old = list(_pre_stamp_gen(monkeypatch, _COLUMN).state_dict())
    new = list(_gen(_COLUMN).state_dict())
    assert sorted(set(new) - set(old)) == [GEOMETRY_RULE_KEY]
    assert [k for k in new if k != GEOMETRY_RULE_KEY] == old


def test_a_pre_stamp_column_checkpoint_needs_the_declaration_and_then_loads_strictly(monkeypatch):
    old = _pre_stamp_gen(monkeypatch, _COLUMN).state_dict()
    with pytest.raises(ConfigurationError, match="no geometry_rule marker"):
        _gen(_COLUMN).load_state_dict(old, strict=True)
    _gen(_COLUMN, **{LEGACY_MARKERS_KNOB: {"geometry_rule": "column"}}).load_state_dict(
        old, strict=True
    )


# --- kspace_pe_gap_rule: column keeps the pre-change plane by declaration -------------


def _pre_change_pe_gap(support: torch.Tensor) -> torch.Tensor:
    """The pe_gap plane as the build before the change computed it, written out literally."""
    m_t = support.float()
    gap = nearest_known_column_distance(m_t[:, 0].amax(dim=-2) > 0)
    return gap[:, None, None, :].expand_as(m_t)


def _pe_gap_plane(model: kcd.KSpaceColdDiffusionGenerator, support: torch.Tensor) -> torch.Tensor:
    x = torch.zeros(support.shape[0], 2, *support.shape[-2:])
    planes = model._geometry_planes(x, support, None)
    return planes[:, model.kspace_geometry_planes.index("pe_gap")][:, None]


def _scattered_support() -> torch.Tensor:
    """Bins known off any single line axis, so the three rules all disagree."""
    support = torch.zeros(2, 1, 16, 16)
    support[0, 0, 3, 5] = support[0, 0, 10, 12] = support[1, 0, 8, 1] = 1.0
    return support


@pytest.mark.parametrize("acceleration", [_RADIAL, _ROW], ids=["2-D", "row"])
def test_column_loads_a_pre_change_checkpoint_and_builds_the_pre_change_plane(
    monkeypatch, acceleration
):
    old = _pre_stamp_gen(monkeypatch, acceleration).state_dict()
    model = _gen(
        acceleration,
        **{PE_GAP_RULE_KNOB: "column", LEGACY_MARKERS_KNOB: {"geometry_rule": "column"}},
    )
    assert int(model.state_dict()[GEOMETRY_RULE_KEY]) == 1
    model.load_state_dict(old, strict=True)
    support = _scattered_support()
    assert torch.equal(_pe_gap_plane(model, support), _pre_change_pe_gap(support))
    assert not torch.equal(_pe_gap_plane(_gen(acceleration), support), _pre_change_pe_gap(support))
    # complex_unet publishes no backbone record; a stub one shows the generator half.
    inner = getattr(model.backbone, "backbone", model.backbone)
    inner.mechanism_record = {}
    assert model.mechanism_record["generator"][PE_GAP_RULE_KNOB] == "column"


@pytest.mark.parametrize("strict", [True, False])
def test_family_refuses_a_column_stamped_checkpoint_naming_the_knob(strict):
    old = _gen(_RADIAL, **{PE_GAP_RULE_KNOB: "column"}).state_dict()
    with pytest.raises(
        ConfigurationError,
        match=rf"retrain the arm, or declare model\.model_kwargs\.{PE_GAP_RULE_KNOB}: column to keep the pre-change plane",
    ):
        _gen(_RADIAL, **{PE_GAP_RULE_KNOB: "family"}).load_state_dict(old, strict=strict)


@pytest.mark.parametrize("strict", [True, False])
def test_column_refuses_a_family_stamped_checkpoint(strict):
    stamped = _gen(_RADIAL).state_dict()
    with pytest.raises(
        ConfigurationError, match=rf"2-D city-block.*remove the {PE_GAP_RULE_KNOB}: column"
    ):
        _gen(_RADIAL, **{PE_GAP_RULE_KNOB: "column"}).load_state_dict(stamped, strict=strict)


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ("columns", r"must be one of \['family', 'column'\], got 'columns'"),
        (True, r"must be one of \['family', 'column'\], got True"),
    ],
)
def test_an_unknown_rule_raises_at_build_and_in_the_audit_owner(value, match):
    kwargs = {"backbone": {"type": "complex_unet"}, PE_GAP_RULE_KNOB: value}
    assert any(PE_GAP_RULE_KNOB in d for d in backbone_kwargs_defects(kwargs))
    with pytest.raises(ValueError, match=match):
        _gen(_RADIAL, **{PE_GAP_RULE_KNOB: value})


def test_the_rule_without_a_pe_gap_plane_is_inert_and_raises():
    kwargs = {PE_GAP_RULE_KNOB: "column", "kspace_geometry_planes": ["support", "acquired"]}
    assert backbone_kwargs_defects(kwargs) == [
        f"{PE_GAP_RULE_KNOB} selects the pe_gap plane's rule, and this arm builds no pe_gap "
        "plane (backbone without geometry planes, or kspace_geometry_planes without pe_gap). "
        "Remove the key."
    ]
    assert backbone_kwargs_defects({PE_GAP_RULE_KNOB: "column"}) == []


@pytest.mark.parametrize("setting", ["family", "column"])
def test_a_column_family_arm_is_unchanged_under_either_setting(setting):
    reference = _gen(_COLUMN)
    model = _gen(_COLUMN, **{PE_GAP_RULE_KNOB: setting})
    assert list(model.state_dict()) == list(reference.state_dict())
    model.load_state_dict(reference.state_dict(), strict=True)
    support = _scattered_support()
    assert torch.equal(_pe_gap_plane(model, support), _pe_gap_plane(reference, support))
    assert torch.equal(_pe_gap_plane(model, support), _pre_change_pe_gap(support))
