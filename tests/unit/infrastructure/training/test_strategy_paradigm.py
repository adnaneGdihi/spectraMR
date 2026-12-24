"""Every strategy class declares the paradigm ``training.training_mode`` used to carry.

``paradigm_of`` reads ``StrategyCapabilities.paradigm`` from the class the config resolves
to. The characterization test pins it to what each arm declares today: an arm's
``training_mode`` must equal its class's declared paradigm, except for the listed
(class, mode) pairs, which are the arms whose readers will see a different string once
they move onto ``paradigm_of``.
"""

from __future__ import annotations

import functools
import importlib
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training import strategy_factory as sf
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.models.capabilities import StrategyCapabilities
from tests.utils.corpus import tracked_yamls

REPO = Path(__file__).resolve().parents[4]
TABLE = sf.TrainingStrategyFactory.STRATEGY_CLASS_PATHS

# (class, training_mode written by arms today) -> the paradigm the class declares.
REMAPPED: dict[tuple[str, str], str] = {
    ("CycleBlochStrategy", "reconstruction"): "cycle_bloch",
    ("DiffusionTrainingStrategy", "reconstruction"): "diffusion",
    ("DiffusionTrainingStrategy", "tissue_diffusion_pretrain"): "diffusion",
    ("DomainAdaptationTrainingStrategy", "domain_adaptation"): "adaptation",
    # Cold diffusion is not score-based; three arms mislabel it `diffusion` today.
    ("GraphColdDiffusionStrategy", "diffusion"): "cold_diffusion",
    ("GraphColdDiffusionStrategy", "kspace_cold_diffusion"): "cold_diffusion",
    ("MAEPretrainingStrategy", "mae"): "ssl",
    ("PhysicsDrivenTrainingStrategy", "reconstruction"): "physics_driven",
    ("SSDUReconstructionStrategy", "robust_ssdu"): "ssdu",
    **{
        ("ReconstructionTrainingStrategy", mode): "reconstruction"
        for mode in (
            "fisher_rao_flow",
            "frontdoor_federated",
            "frontdoor_scanner",
            "heisenberg_phase",
            "hjb_trajectory",
            "hjb_waveform",
            "hodge_motion",
            "hyperbolic_cardiac",
            "koopman_fmri",
            "primary_ideal",
            "sheaf_kspace",
            "sheaf_multi_contrast",
            "sle_compressed_sensing",
            "spectral_triple",
            "stein_federated",
            "tropical_mrf",
            "tropical_quantitative_maps",
        )
    },
}


def _load(path: str) -> type:
    module, name = path.rsplit(".", 1)
    return getattr(importlib.import_module(module), name)


def _config(**training: object) -> SimpleNamespace:
    fields = {"strategy_class": None, "training_mode": None, **training}
    return SimpleNamespace(training=SimpleNamespace(**fields))


@pytest.mark.parametrize("path", sorted(set(TABLE.values())))
def test_every_registered_strategy_declares_a_paradigm(path: str) -> None:
    assert _load(path).resolve_paradigm(None), f"{path} declares no paradigm"


def test_paradigm_of_reads_the_resolved_class() -> None:
    assert sf.paradigm_of(_config(strategy_class="gan")) == "gan"
    assert sf.paradigm_of(_config(strategy_class="cycle_bloch")) == "cycle_bloch"


def test_paradigm_of_refuses_an_undeclared_class(monkeypatch: pytest.MonkeyPatch) -> None:
    class Undeclared(BaseTrainingStrategy):
        capabilities = StrategyCapabilities()

    monkeypatch.setattr(
        sf.TrainingStrategyFactory, "get_strategy_class", lambda self, config: Undeclared
    )
    with pytest.raises(ConfigurationError, match="declares no paradigm"):
        sf.paradigm_of(_config(strategy_class="anything"))


def test_training_mode_rung_is_marked_deprecated() -> None:
    marked = sf.TrainingStrategyFactory._load_from_training_mode
    assert "strategy_class" in getattr(marked, "__deprecated__", "")


@functools.cache
def _arms() -> tuple[tuple[str, str, type], ...]:
    out = []
    for p in _yaml_files():
        try:
            doc = yaml.load(p.read_text(), Loader=yaml.CSafeLoader)
        except (yaml.YAMLError, UnicodeDecodeError):
            continue
        training = doc.get("training") if isinstance(doc, dict) else None
        if not isinstance(training, dict):
            continue
        mode, sc = training.get("training_mode"), training.get("strategy_class")
        if not isinstance(mode, str) or not mode:
            continue
        path = TABLE.get(sc, sc) if isinstance(sc, str) and sc else TABLE.get(mode)
        if not path or "." not in path:
            continue
        try:
            cls = _load(path)
        except (ImportError, AttributeError):
            continue  # an arm that cannot load is the config-load gate's finding, not this one's
        out.append((str(p.relative_to(REPO)), mode, cls))
    return tuple(out)


def _drift() -> list[tuple[str, str, str, str | None]]:
    return [
        (arm, cls.__name__, mode, cls.resolve_paradigm(None))
        for arm, mode, cls in _arms()
        if cls.resolve_paradigm(None) != REMAPPED.get((cls.__name__, mode), mode)
    ]


@functools.cache
def _yaml_files() -> tuple[Path, ...]:
    return tuple(
        p
        for p in tracked_yamls(REPO)
        # run outputs (gitignored experiments/results/) are copies of arms, not arms
        if {".venv", "node_modules", "results"}.isdisjoint(p.relative_to(REPO).parts)
    )


def _files_declaring_training_mode() -> int:
    """Counted from the text, independently of the YAML scan it is the floor for."""
    pattern = re.compile(r"^\s+training_mode:\s*\S", re.MULTILINE)
    return sum(bool(pattern.search(p.read_text(errors="ignore"))) for p in _yaml_files())


def test_declared_paradigm_matches_what_arms_declare_today() -> None:
    # The corpus drains `training_mode` cohort by cohort, so the floor follows what is left.
    # Half, not all: campaigns, the schema reference and unloadable arms also match the text.
    declaring = _files_declaring_training_mode()
    if declaring == 0:
        pytest.skip("no arm declares training_mode any more: this characterization is spent")
    assert 2 * len(_arms()) >= declaring, (
        f"corpus scan loaded {len(_arms())} of {declaring} arms that declare training_mode; "
        "the comparison is vacuous"
    )
    drift = _drift()
    assert not drift, drift[:10]


def test_planted_misdeclaration_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    gan = _load(TABLE["gan"])
    assert any(cls is gan for _, _, cls in _arms()), "no GAN arm to plant against"
    monkeypatch.setattr(gan, "capabilities", StrategyCapabilities(paradigm="reconstruction"))
    assert any(row[1] == gan.__name__ for row in _drift())


DRIFT_RECORD = Path(__file__).with_name("paradigm_drift_validated_active.txt")


def test_validated_and_active_drift_record_is_current() -> None:
    """Arms recorded as running with no paradigm before PR 1b still exist and still have none."""
    listed = [
        line.split("#", 1)[0].strip()
        for line in DRIFT_RECORD.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert listed, "the drift record is empty"
    for arm in listed:
        doc = yaml.load((REPO / arm).read_text(), Loader=yaml.CSafeLoader)
        training = doc["training"]
        assert training.get("strategy_class"), arm
        assert not training.get("training_mode"), (
            f"{arm} now declares training_mode; update the record"
        )
