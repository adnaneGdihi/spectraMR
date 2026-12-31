"""``data.scanner_twin.generators``: what each pathology accepts, and that a choice changes the item."""

from typing import Any, cast

import numpy as np
import pytest
import torch

pytest.importorskip("spectramr_io.tumour_growth", reason="needs a spectramr_io with the twins")

from pydantic import ValidationError

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_generators import GENERATORS, accepted_generators
from spectramr.core.frozen_weights_port import bind_frozen_loader
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._twin_generators import GENERATOR_REGISTRY
from spectramr.infrastructure.checkpointing.frozen import (
    TrainingPeopleOverlapError,
    load_frozen,
    write_training_record,
)
from spectramr.models.init_registry import populate_model_registry
from spectramr.models.registry import get_model_class
from tests.fixtures.frozen_checkpoint import write_checkpoint

CLASSES = ["brain/tumour", "brain/multiple_sclerosis", "brain/stroke/acute"]


@pytest.fixture(scope="module", autouse=True)
def ready():
    populate_model_registry()
    bind_frozen_loader(load_frozen)


def config(generators, **more):
    return ScannerTwinConfigSchema(patients=CLASSES, generators=generators, **more)


def lesion(choice, patient_class="brain/tumour", seed=11, **more):
    grid = None if choice is None or choice["name"] == "analytic" else 2.0
    generators = {} if choice is None else {patient_class: choice}
    scanner = TwinScanner(config(generators, growth_grid_mm=grid, **more))
    return scanner.render(patient_class, seed)


def test_the_registry_holds_every_generator_the_schema_names():
    assert set(GENERATOR_REGISTRY) == set(GENERATORS) - {"analytic"}


@pytest.mark.parametrize(
    ("patient_class", "item", "accepted"),
    [
        ("brain/stroke/acute", "scan", GENERATORS),
        ("heart/infarct/acute", "scan", GENERATORS),
        ("abdomen/liver_lesion", "volume", GENERATORS),
        ("abdomen/fatty_liver", "scan", ("analytic",)),
        ("prostate/cancer", "stack", GENERATORS),
        ("brain/multiple_sclerosis", "course", ("analytic",)),
        ("brain/tumour", "course", ("analytic", "fisher_kpp", "heterogeneous", "kan")),
        ("knee/cartilage_damage", "scan", ("analytic",)),
        ("brain/measured/tumour", "scan", ("fisher_kpp", "heterogeneous", "kan", "learned")),
        ("brain/measured/tumour", "volume", ("fisher_kpp", "heterogeneous", "kan", "learned")),
    ],
)
def test_what_a_pathology_accepts(patient_class, item, accepted):
    assert accepted_generators(patient_class, item) == accepted


def test_a_choice_a_class_does_not_accept_is_refused_with_what_it_does():
    with pytest.raises(ValidationError, match=r"does not accept \['fisher_kpp'\].*\['analytic'\]"):
        ScannerTwinConfigSchema(
            patients=["knee/cartilage_damage"],
            generators={"knee/cartilage_damage": {"name": "fisher_kpp"}},
        )
    with pytest.raises(ValidationError, match="list each generator once"):
        config({"brain/tumour": [{"name": "analytic"}, {"name": "analytic"}]})


BODY = ["heart/infarct/acute", "abdomen/liver_lesion", "prostate/cancer"]


def body_config(patient_class, name, **more):
    return ScannerTwinConfigSchema(
        patients=[patient_class],
        generators={patient_class: {"name": name}},
        matrix=128,
        protocols={"t1w": {"tr_ms": 500, "te_ms": 15}},
        protocol_of={patient_class.split("/")[0]: ["t1w"]},
        **more,
    )


@pytest.mark.parametrize("patient_class", BODY)
@pytest.mark.parametrize("name", ["fisher_kpp", "heterogeneous", "kan"])
def test_each_generator_grows_each_body_lesion(patient_class, name):
    grown = TwinScanner(body_config(patient_class, name)).render(patient_class, 11)
    assert grown.record["generator"] == name and grown.lesion.any()


@pytest.mark.parametrize(
    ("patient_class", "more"),
    [("prostate/cancer", {}), ("brain/tumour", {"item": "stack"})],
)
def test_a_2d_prior_is_refused_where_it_cannot_draw(patient_class, more):
    choice = {"name": "learned", "checkpoint": "a.pt"}
    kwargs: dict[str, Any] = {"growth_grid_mm": 2.0, "generators": {patient_class: choice}, "matrix": 128}
    if more:
        kwargs |= {"neighbor_slices": 1, "protocols": {k: {"tr_ms": 500, "te_ms": 15} for k in "ab"}}
        kwargs["protocol_of"] = {"brain": ["a", "b"]}
    else:
        kwargs |= {"protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "protocol_of": {"prostate": ["t1w"]}}
    with pytest.raises(ValidationError, match="need dimensions: 3"):
        ScannerTwinConfigSchema(patients=[patient_class], **kwargs, **more)


@pytest.mark.parametrize("patient_class", CLASSES)
@pytest.mark.parametrize("name", ["fisher_kpp", "heterogeneous", "kan"])
def test_each_generator_reshapes_each_pathology(patient_class, name):
    analytic = lesion(None, patient_class)
    options = {"coefficient_std": 0.5} if name == "kan" else {}
    grown = lesion({"name": name, **options}, patient_class)
    assert grown.record["generator"] == name
    assert grown.lesion.any() and not torch.equal(grown.lesion, analytic.lesion)
    assert torch.equal(grown.t2_ms, lesion({"name": name, **options}, patient_class).t2_ms)


def test_the_fields_of_a_heterogeneous_tumour_are_set_and_recorded():
    plain, own = {"name": "heterogeneous"}, {"satellites": 0.0, "sigma_d": 0.0}
    generators = config({"brain/tumour": plain | {"fields": own}}, growth_grid_mm=2.0)
    grower = TwinScanner(generators).generators.growers["brain/tumour"][0][1]
    assert (grower.fields.satellites, grower.fields.sigma_d, grower.fields.rim) == (0.0, 0.0, 0.474)
    assert grower.record()["fields"]["satellites"] == 0.0
    assert not torch.equal(lesion(plain | {"fields": own}).lesion, lesion(plain).lesion)
    unset = TwinScanner(config({"brain/tumour": plain}, growth_grid_mm=2.0)).generators
    assert "fields" not in unset.record()["brain/tumour"][0]


def test_the_grown_lesion_takes_the_pathology_values():
    analytic = lesion(None, "brain/stroke/acute")
    grown = lesion({"name": "fisher_kpp"}, "brain/stroke/acute")
    for q in ("t2_ms", "adc"):
        want = getattr(analytic, q)[analytic.lesion >= 0.5].median()
        got = getattr(grown, q)[grown.lesion >= 0.5].median()
        assert got == pytest.approx(float(want), rel=0.05)


@pytest.mark.parametrize(
    "options",
    [
        {"days": [600, 600]},
        {"rho_per_day": [0.03, 0.03], "days": [200, 200]},
        {"white_over_grey": 1.0, "days": [300, 300]},
        {"d_grey_mm2_per_day": 0.02, "days": [300, 300]},
        {"visible_density": 0.4, "days": [300, 300]},
    ],
)
def test_each_growth_option_changes_the_tumour(options):
    base = lesion({"name": "fisher_kpp", "days": [300, 300]})
    other = lesion({"name": "fisher_kpp"} | options)
    assert not torch.equal(base.lesion, other.lesion)


@pytest.mark.parametrize(
    "options",
    [
        {"reaction_coefficients": [2.0] + [0.0] * 9},
        {"diffusion_coefficients": [-3.0] + [0.0] * 9},
        {"coefficient_std": 1.0},
    ],
)
def test_each_kan_option_changes_the_tumour(options):
    base = lesion({"name": "kan", "days": [300, 300]})
    other = lesion({"name": "kan", "days": [300, 300]} | options)
    assert not torch.equal(base.lesion, other.lesion)


def test_a_list_draws_one_generator_per_patient_by_weight():
    rows = [{"name": "fisher_kpp", "weight": 1.0}, {"name": "kan", "weight": 1.0}]
    scanner = TwinScanner(config({"brain/tumour": rows}))
    drawn = {cast(Any, scanner.generators.choose("brain/tumour", s)).name for s in range(40)}
    assert drawn == {"fisher_kpp", "kan"}
    only = TwinScanner(config({"brain/tumour": [rows[0], rows[1] | {"weight": 1e-9}]}))
    assert {cast(Any, only.generators.choose("brain/tumour", s)).name for s in range(40)} == {
        "fisher_kpp"
    }
    assert scanner.generators.record()["brain/tumour"][1]["name"] == "kan"


def test_the_longest_prefix_names_the_generator():
    scanner = TwinScanner(
        config({"brain/stroke": {"name": "kan"}, "brain/stroke/acute": {"name": "fisher_kpp"}})
    )
    assert cast(Any, scanner.generators.choose("brain/stroke/acute", 1)).name == "fisher_kpp"
    assert scanner.generators.choose("brain/tumour", 1) is None


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    populate_model_registry()
    out = tmp_path_factory.mktemp("weights")
    prior = write_checkpoint(out / "prior.pt", get_model_class("lesion_growth_prior")())
    model = get_model_class("kan_growth_law")()
    model.set_coefficients(model.diffusion, torch.tensor([-3.0] + [0.0] * 9))
    return prior, write_checkpoint(out / "law.pt", model)


@pytest.mark.parametrize("name", ["learned", "kan"])
def test_weights_are_loaded_frozen_stamped_and_checked(checkpoints, name):
    path = checkpoints[name == "kan"]
    choice = {"name": name, "checkpoint": str(path), "training_people": "unknown"}
    cfg = config({"brain/tumour": choice}, growth_grid_mm=2.0)
    scanner = TwinScanner(cfg)
    assert scanner.render("brain/tumour", 11).lesion.any()
    stamp = scanner.generators.record()["brain/tumour"][0]["weights"]
    assert len(stamp["sha256"]) == 64 and stamp["training_people"] == "unknown"
    with pytest.raises(ValueError, match="config declares"):
        TwinScanner(config({"brain/tumour": choice | {"sha256": "0" * 64}}, growth_grid_mm=2.0))
    with pytest.raises(FileNotFoundError, match="no record of its training people"):
        TwinScanner(
            config({"brain/tumour": choice | {"training_people": "record"}}, growth_grid_mm=2.0)
        )


def test_a_checkpoint_trained_on_a_volunteer_is_refused(checkpoints, tmp_path):
    path = write_checkpoint(tmp_path / "law.pt", get_model_class("kan_growth_law")())
    write_training_record(path, "maps", ["A"])
    for name in "ABC":
        for key in ("T1", "T2", "M0"):
            np.save(tmp_path / f"{name}_{key}.nii", np.zeros(1))
    with pytest.raises(TrainingPeopleOverlapError, match="trained on 1"):
        TwinScanner(
            ScannerTwinConfigSchema(
                matrix=64,
                patients=["brain/measured/tumour"],
                measured={
                    "pattern": str(tmp_path / "{volunteer}_{map}.nii.npy"),
                    "field_t": 3.0, "slices": (0, 0),
                    "train": ["A"], "probe": ["B"], "heldout": ["C"],
                },
                generators={"brain/measured/tumour": {"name": "kan", "checkpoint": str(path)}},
            )
        )  # fmt: skip
