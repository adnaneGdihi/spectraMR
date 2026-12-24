"""Planted registrations for the capability seat: the owner's own knob check and the rung-blind check."""

from __future__ import annotations

import pytest
from torch import nn

from spectramr.models.generators import backbone_builders, backbone_capabilities
from spectramr.models.generators.backbone_builders import register_backbone
from spectramr.models.generators.backbone_capabilities import (
    BackboneCapabilities,
    backbone_knob_defects,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.refusals import (
    backbone_kwargs_defects,
)


@pytest.fixture
def isolated_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        backbone_builders, "BACKBONE_BUILDERS", dict(backbone_builders.BACKBONE_BUILDERS)
    )
    monkeypatch.setattr(
        backbone_capabilities,
        "BACKBONE_CAPABILITIES",
        dict(backbone_capabilities.BACKBONE_CAPABILITIES),
    )


def _plant(name: str, caps: BackboneCapabilities) -> None:
    register_backbone(name, capabilities=caps)(lambda ctx: nn.Identity())


def test_the_owner_runs_its_own_knob_check(isolated_tables) -> None:
    seen: list[dict] = []
    _plant("planted_net", BackboneCapabilities(knob_defects=lambda kw: seen.append(dict(kw)) or ["own"]))
    assert backbone_knob_defects("planted_net", {"planted_net_depth": 3}) == ["own"]
    assert seen == [{"planted_net_depth": 3}]
    assert backbone_knob_defects("complex_unet", {"planted_net_depth": 3}) == []


def test_a_rung_blind_registration_is_refused(isolated_tables) -> None:
    _plant("planted_blind", BackboneCapabilities(reads_timestep=False, reads_mask=False))
    defects = backbone_kwargs_defects({"backbone": {"type": "planted_blind"}})
    assert any("cannot tell its rungs apart" in d for d in defects)


def test_reading_the_mask_is_enough_to_tell_the_rungs_apart(isolated_tables) -> None:
    _plant("planted_masked", BackboneCapabilities(reads_timestep=False, reads_mask=True))
    defects = backbone_kwargs_defects({"backbone": {"type": "planted_masked"}})
    assert not any("rungs apart" in d for d in defects)


def test_existing_registrations_keep_the_defaults() -> None:
    dit = backbone_capabilities.backbone_capabilities("dit")
    assert dit == BackboneCapabilities()
    assert backbone_capabilities.backbone_capabilities("no_such_net") is None


@pytest.mark.parametrize(
    ("name", "score", "maps"),
    [
        ("score_mri", True, True),
        ("classical_sense", False, True),
        ("modl", False, True),
        ("e2e_varnet", False, None),  # e2e_varnet_sens_maps decides per instance
        ("dit", False, None),
    ],
)
def test_score_prior_and_coil_map_facts_live_on_the_registration(name, score, maps) -> None:
    caps = backbone_capabilities.backbone_capabilities(name)
    assert (caps.trains_by_score_matching, caps.reads_coil_maps) == (score, maps)


def test_the_score_prior_set_is_derived_from_the_table(isolated_tables) -> None:
    assert backbone_capabilities.score_prior_backbones() == {"score_mri"}
    _plant("planted_prior", BackboneCapabilities(trains_by_score_matching=True))
    assert "planted_prior" in backbone_capabilities.score_prior_backbones()


def test_an_empty_table_refuses_instead_of_answering_no(monkeypatch) -> None:
    monkeypatch.setattr(backbone_capabilities, "BACKBONE_CAPABILITIES", {})
    with pytest.raises(RuntimeError, match="trains_by_score_matching"):
        backbone_capabilities.score_prior_backbones()


def test_a_score_prior_arm_is_recognised_from_a_cold_import() -> None:
    """Registered is not reachable: the audit's import alone must fill the table."""
    import subprocess
    import sys

    code = (
        "from types import SimpleNamespace as N;"
        "from spectramr.infrastructure.training.strategies.score_sde_config import "
        "is_score_prior_arm as f;"
        "print(f(N(model=N(model_kwargs={'backbone': {'type': 'score_mri'}}))),"
        " f(N(model=N(model_kwargs={'backbone': {'type': 'modl'}}))))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split()[-2:] == ["True", "False"]


def test_the_timestep_decider_reads_the_registration(isolated_tables) -> None:
    _plant("planted_masked", BackboneCapabilities(reads_timestep=False, reads_mask=True))
    assert backbone_capabilities.backbone_reads_timestep("planted_masked") is False
    assert backbone_capabilities.backbone_reads_timestep("dit") is True
    assert backbone_capabilities.backbone_reads_timestep("unet") is True
    assert backbone_capabilities.backbone_reads_timestep("swinir") is False
    assert "planted_masked" not in backbone_capabilities.timestep_reading_backbones()


def test_the_timestep_decider_refuses_an_unknown_backbone() -> None:
    with pytest.raises(ValueError, match="Unknown backbone_type 'no_such_net'"):
        backbone_capabilities.backbone_reads_timestep("no_such_net")


def test_the_former_chain_backbones_are_registered_and_refuse_an_ignored_contrast() -> None:
    from spectramr.models.generators.backbone_builders import BACKBONE_BUILDERS

    former = {
        "complex_unet", "diff_varnet", "diff_varnet_kan", "nafnet", "restormer",
        "swin_diff_rec", "swin_diff_rec_kan", "swin_transformer", "swinir", "unet",
        "vision_mamba", "vision_transformer",
    }  # fmt: skip
    assert former <= set(BACKBONE_BUILDERS)
    refusing = {n for n, c in backbone_capabilities.BACKBONE_CAPABILITIES.items() if c.refuses_ignored_contrast}
    assert refusing == former
