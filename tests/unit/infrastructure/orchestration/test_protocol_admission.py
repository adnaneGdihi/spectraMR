"""SPEC-LIFECYCLE-001 H9, U8: ``campaign.protocol`` is admitted at submit; every refusal fires on a dry run."""

import pytest
import yaml

from spectramr.config.schemas.campaign import CampaignConfigSchema
from spectramr.config.schemas.enums import ShiftAxis
from spectramr.config.schemas.evaluation_protocol import EvaluationProtocolSchema, ShiftTuple
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.orchestration.campaign_orchestrator import CampaignOrchestrator
from spectramr.infrastructure.orchestration.protocol_admission import (
    refuse_ensembles_without_seed_replicates,
    refuse_protocol_without_classical_baseline,
)
from spectramr.models.generators.classical_sense_backbone import ClassicalSenseBackbone

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _slurm_account(monkeypatch):
    monkeypatch.setenv("SPECTRAMR_SLURM_ACCOUNT", "test_alloc")
    monkeypatch.delenv("SPECTRAMR_SLURM_MAIL_USER", raising=False)


def _write_arms(tmp_path, hall=("nse_hall",)):
    for name, model in (("learned", "unet"), ("classical", "classical_sense")):
        (tmp_path / f"{name}.yaml").write_text(
            yaml.safe_dump(
                {"model": {"model_type": model}, "metrics": {"compute": ["psnr", *hall]}}
            )
        )


def _campaign(tmp_path, protocol=None, seeds=3, **extra):
    arms = [
        {
            "name": f"learned_seed{i}",
            "config": str(tmp_path / "learned.yaml"),
            "tags": {"seed": str(i)},
        }
        for i in range(seeds)
    ]
    arms.append({"name": "classical", "config": str(tmp_path / "classical.yaml")})
    body = {
        "name": "c",
        "execution": "parallel",
        "output_dir": str(tmp_path / "out"),
        "experiments": arms,
    }
    if protocol is not None:
        body["protocol"] = protocol
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({**body, **extra}))
    return path


def _submit(tmp_path, path):
    CampaignOrchestrator(base_dir=str(tmp_path), dry_run=True).submit_campaign(str(path))


GOOD = {
    "final": True,
    "shift_axes": ["field"],
    "test_shift": {"field": 1.5},
    "classical_baselines": ["classical"],
}


def test_a_conforming_protocol_campaign_is_admitted(tmp_path):
    _write_arms(tmp_path)
    _submit(tmp_path, _campaign(tmp_path, GOOD))
    assert (tmp_path / "out" / "campaign_state.json").is_file()


def test_a_campaign_without_a_protocol_is_unchanged(tmp_path):
    _write_arms(tmp_path, hall=())
    _submit(tmp_path, _campaign(tmp_path))
    assert CampaignConfigSchema.from_yaml(str(tmp_path / "c.yaml")).protocol is None


@pytest.mark.parametrize(
    ("protocol", "hall", "match"),
    [
        (GOOD, (), "nse_hall"),  # U8
        ({**GOOD, "classical_baselines": ["learned_seed0"]}, ("nse_hall",), "parameter_free"),  # H9
        ({**GOOD, "classical_baselines": ["nope"]}, ("nse_hall",), "nope"),
    ],
)
def test_each_refusal_fires_on_a_dry_run_before_anything_is_written(
    tmp_path, protocol, hall, match
):
    _write_arms(tmp_path, hall=hall)
    with pytest.raises(ConfigurationError, match=match):
        _submit(tmp_path, _campaign(tmp_path, protocol))
    assert not (tmp_path / "out").exists()


def test_h9_needs_a_parameter_free_arm_only_with_shift_axes():
    refuse_protocol_without_classical_baseline(EvaluationProtocolSchema(), {})
    protocol = EvaluationProtocolSchema(
        shift_axes=[ShiftAxis.FIELD], test_shift=ShiftTuple(field=3.0), classical_baselines=["s"]
    )
    refuse_protocol_without_classical_baseline(protocol, {"s": ClassicalSenseBackbone})
    with pytest.raises(ConfigurationError, match="parameter_free"):
        refuse_protocol_without_classical_baseline(protocol, {"s": object})


def test_an_ensemble_needs_a_seeded_replicate_group_and_uncertainty_evaluation():
    spec = {"name": "e", "replicate_group": "learned"}
    protocol = EvaluationProtocolSchema(ensembles=[spec])
    refuse_ensembles_without_seed_replicates(protocol, {"learned": 3}, True)
    with pytest.raises(ConfigurationError, match="at least 2 seeds"):
        refuse_ensembles_without_seed_replicates(protocol, {"learned": 1, "other": 4}, True)
    with pytest.raises(ConfigurationError, match="compute_uncertainty"):
        refuse_ensembles_without_seed_replicates(protocol, {"learned": 3}, False)
    refuse_ensembles_without_seed_replicates(EvaluationProtocolSchema(), {}, False)


def test_an_ensemble_over_an_unknown_group_is_refused_on_a_dry_run(tmp_path):
    _write_arms(tmp_path)
    ens = {"name": "e", "replicate_group": "nope"}
    with pytest.raises(ConfigurationError, match="at least 2 seeds"):
        _submit(tmp_path, _campaign(tmp_path, {**GOOD, "ensembles": [ens]}))
    assert not (tmp_path / "out").exists()
    good = {**ens, "replicate_group": "learned"}
    _submit(tmp_path, _campaign(tmp_path, {**GOOD, "ensembles": [good]}))
