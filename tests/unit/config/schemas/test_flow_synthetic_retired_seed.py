"""``data.flow_synthetic.seed`` is retired: the phantom's seed is ``run.seeds.flow_synthetic``."""

from __future__ import annotations

import pytest

from spectramr.config.schemas.data import DataConfigSchema


def test_the_retired_seed_key_names_its_replacement() -> None:
    with pytest.raises(ValueError, match=r"run\.seeds\.flow_synthetic"):
        DataConfigSchema(
            dataset_type="flow_synthetic",
            phase_contrast={"enabled": True, "venc": 1.5},
            flow_synthetic={
                "enabled": True,
                "grid": (16, 24, 20),
                "frames": 4,
                "coils": 2,
                "seed": 0,
            },
        )
