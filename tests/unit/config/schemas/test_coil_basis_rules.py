"""Each coil-basis route is raised by its own validator through ``coil_basis_refusals``.

The proven decision is ``tests/verification/bend/test_bend_coil_basis_admissibility.py``;
this file pins the call sites: a perturbed coil-agnostic arm loaded through
``TrainingSettings.from_yaml`` raises the route's message, and the data blocks decide
only the routes they can see.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from spectramr.config.schemas import coil_basis_rules as rules
from spectramr.config.schemas.data import CoilsConfigSchema
from spectramr.config.settings import TrainingSettings

ARM = (
    Path(__file__).resolve().parents[4]
    / "experiments/inprogress/kspace_filling/coil_agnostic/experiment_11_c0_coil_agnostic.yaml"
)


def _no_subset(d: dict) -> None:
    d["data"]["coils"]["dropout"] = {"probability": 0.0}


def _set(path: str, value: object):
    def plant(d: dict) -> None:
        *head, last = path.split(".")
        node = d
        for key in head:
            node = node[key]
        node[last] = value

    return plant


# The block decides coil handling, so a flatten plant sets the block and the mode it derives.
_FLATTEN = (
    _set("physics.coil_processing.output", {"domain": "kspace", "channels": "real_interleaved"}),
    _set("data.coils.processing_mode", "flatten"),
)

# route -> (plants applied to the coil-agnostic arm, a fragment of the route's message)
ROUTES = {
    rules.SUBSET_ON_COMBINED_COILS: (
        [*_FLATTEN],
        "drop physical coils; processing_mode='flatten'",
    ),
    rules.WHITENING_ON_COMBINED_COILS: (
        [_no_subset, *_FLATTEN],
        "whitening mixes the physical coils",
    ),
    rules.WHITENED_SOURCE_UNWHITENED: (
        [_no_subset, _set("data.coils.whitening.enabled", False)],
        "whitened is unit noise per coil",
    ),
    rules.WHITENING_WITH_RAW_SOURCE: (
        [_set("physics.data_consistency.noise_sigma_source", "estimate")],
        "noise_sigma_source='estimate' would describe the raw basis",
    ),
    rules.WHITENING_OUTSIDE_KSPACE_COLD_DIFFUSION: (
        [_no_subset, _set("model.model_type", "standard_unet")],
        "model.model_type='standard_unet' would be scored in the whitened basis",
    ),
    rules.SUBSET_UNWHITENED: (
        [
            _set("data.coils.whitening.enabled", False),
            _set("physics.data_consistency.noise_sigma_source", "estimate"),
        ],
        "eval_keep need data.coils.whitening.enabled",
    ),
    rules.SUBSET_BACKBONE_NOT_COIL_AGNOSTIC: (
        [_set("model.model_kwargs.backbone.type", "complex_unet")],
        "backbone_type='complex_unet' is not one of",
    ),
    rules.FULL_REFERENCE_UNPAIRED: (
        [
            _set("data.coils.eval_keep", [0, 1]),
            _set("validation.scoring.output_transform", "ifft_magnitude"),
        ],
        "output_transform='ifft_magnitude' has no such pairing",
    ),
}


def _load(tmp_path: Path, plants) -> TrainingSettings:
    d = copy.deepcopy(yaml.safe_load(ARM.read_text()))
    for plant in plants:
        plant(d)
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(d, sort_keys=False))
    return TrainingSettings.from_yaml(path)


def test_every_route_has_a_planted_arm() -> None:
    assert set(ROUTES) == set(rules.ROUTES)


def test_the_unplanted_arm_is_admitted(tmp_path: Path) -> None:
    settings = _load(tmp_path, [])
    assert rules.coil_basis_refusals(rules.coil_basis_facts(settings)) == ()


@pytest.mark.parametrize("route", rules.ROUTES)
def test_each_route_raises_its_message_at_load(route: str, tmp_path: Path) -> None:
    plants, message = ROUTES[route]
    with pytest.raises(ValidationError, match=message.replace("(", r"\(").replace(")", r"\)")):
        _load(tmp_path, plants)


def test_the_coil_block_alone_refuses_a_subset_on_combined_coils() -> None:
    with pytest.raises(ValidationError, match="drop physical coils"):
        CoilsConfigSchema(processing_mode="svd", eval_keep=[0])


def test_without_the_run_only_block_routes_are_decided() -> None:
    facts = rules.CoilBasisFacts(subsets=True, whitening=False, processing_mode="none")
    assert rules.coil_basis_refusals(facts) == ()
    assert set(facts.flags()) == {"sub", "wh", "pn"}


def test_without_a_physics_block_the_sigma_source_is_the_schema_default() -> None:
    """The default is the physics schema's, not a second spelling of it."""
    from types import SimpleNamespace as Ns

    from spectramr.config.schemas.physics import DEFAULT_DC_NOISE_SIGMA_SOURCE

    settings = Ns(
        data=Ns(coils=CoilsConfigSchema()),
        model=Ns(model_type="kspace_cold_diffusion", model_kwargs={}),
        physics=None,
        validation=None,
    )
    assert rules.run_declarations(settings).noise_sigma_source == DEFAULT_DC_NOISE_SIGMA_SOURCE


@pytest.mark.parametrize(
    ("eval_keep", "reference", "full"),
    [(None, None, False), ([0, 1], "full", True), ([0, 1], "subset", False)],
)
def test_the_full_reference_fact_needs_an_eval_keep_pass(eval_keep, reference, full) -> None:
    """The default ``eval_keep_reference: full`` alone does not make a reference arm."""
    extra = {} if reference is None else {"eval_keep_reference": reference}
    assert rules.eval_keep_full(CoilsConfigSchema(eval_keep=eval_keep, **extra)) is full


def test_only_the_sense_adjoint_pairs_with_the_full_reference() -> None:
    assert rules.sense_adjoint_scored("ifft_sense_adjoint")
    assert not any(map(rules.sense_adjoint_scored, (None, "none", "sense_magnitude")))
