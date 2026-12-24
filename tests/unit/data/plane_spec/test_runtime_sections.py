"""The runtime sections stay importable from ``build`` after the split."""

import dataclasses
from typing import cast

from spectramr.data.builders.loader_plan import LoaderPlan
from spectramr.data.plane_spec import build, runtime_sections


def test_build_reexports_the_runtime_sections():
    for name in (
        "collate_section",
        "loader_section",
        "precision_section",
        "seeds_section",
        "writers_section",
        "_HOST_LOADER_FIELDS",
        "CollationStrategySelector",
    ):
        assert getattr(build, name) is getattr(runtime_sections, name)


@dataclasses.dataclass
class _Plan:
    route: str = "plain"


_PLAN = _Plan()


def test_worker_affinity_stays_out_of_the_declared_loader_block():
    from types import SimpleNamespace

    from spectramr.config.schemas.data import DataLoaderConfigSchema

    for mode in ("none", "gpu_local"):
        loader = DataLoaderConfigSchema(worker_affinity=mode)
        section = runtime_sections.loader_section(
            SimpleNamespace(data=SimpleNamespace(loader=loader)), loader_plan=cast(LoaderPlan, _PLAN)
        )
        assert "worker_affinity" not in section["declared"]
        assert "num_workers" in section["declared"]


def test_default_arm_plane_spec_digest_is_frozen():
    """Digest of a default-loader arm; its z-score stage is the plane's ``ZNormalization``."""
    from pathlib import Path

    from spectramr.config.settings import TrainingSettings
    from spectramr.data.plane_spec.spec import build_plane_spec

    arm = Path(__file__).parents[4] / "experiments" / "active" / "dummy_basic.yaml"
    digest = build_plane_spec(TrainingSettings.from_yaml(arm)).digest()
    assert digest == "2353aa655ccf43dabf613e6e1ba619e4c1b8e196e2db90c868e5b6202f9f8fe3"
