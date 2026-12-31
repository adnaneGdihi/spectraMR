"""Populating the model registry must not import heavy optional packages.

Those packages are needed only when a specific model is *built*, so pulling
them in during the registry walk costs seconds of startup for every command.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from tests.unit.models.test_registry_census import GLOBAL_FLOOR

pytestmark = pytest.mark.unit

HEAVY = ("timm", "diffusers", "transformers", "matplotlib.pyplot", "monai")

_PROBE = """
import json, sys, warnings
warnings.simplefilter("ignore")
from spectramr.models.init_registry import populate_model_registry
from spectramr.models.registry import MODEL_REGISTRY
populate_model_registry()
print(json.dumps({"names": sorted(MODEL_REGISTRY), "loaded": [m for m in %r if m in sys.modules]}))
"""


@pytest.fixture(scope="module")
def probe() -> dict:
    out = subprocess.run(
        [sys.executable, "-c", _PROBE % (list(HEAVY),)],
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("module", HEAVY)
def test_heavy_module_not_imported_by_registry_walk(probe: dict, module: str) -> None:
    assert module not in probe["loaded"]


def _disagreements(live: dict, walked: set[str]) -> set[str]:
    """Names one walk has and the other lacks; a toy model of another test has its class elsewhere."""
    extra = {
        name
        for name in live.keys() - walked
        if getattr(live[name].get("class"), "__module__", "").split(".")[0] == "spectramr"
    }
    return extra | (walked - live.keys())


def test_registered_names_match_in_process_walk(probe: dict) -> None:
    """The subprocess walk registers exactly what the census fixture sees."""
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    populate_model_registry()
    assert _disagreements(MODEL_REGISTRY, set(probe["names"])) == set()
    assert len(probe["names"]) >= GLOBAL_FLOOR


def test_only_a_toy_model_is_ignored() -> None:
    toy = {"class": type("Toy", (), {"__module__": "tests.unit.somewhere"})}
    ours = {"class": type("Ours", (), {"__module__": "spectramr.models.somewhere"})}
    live = {"toy": toy, "bare": {"capabilities": None}, "ours": ours}
    assert _disagreements(live, {"ours"}) == set()
    assert _disagreements(live, set()) == {"ours"}
    assert _disagreements(live, {"ours", "gone"}) == {"gone"}
