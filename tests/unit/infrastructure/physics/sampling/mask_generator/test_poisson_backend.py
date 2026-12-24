"""The Poisson mask backend: the retired selector raises, the native draw is stamped and fires."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from spectramr.core import env_names
from spectramr.infrastructure.physics.sampling.mask_generator import poisson_backend as pb
from spectramr.infrastructure.physics.sampling.mask_generator.poisson_backend import (
    ENV_VAR,
    reject_retired_selector,
)



def test_the_retired_variable_name_is_still_registered():
    assert ENV_VAR == "SPECTRAMR_POISSON_MASK_BACKEND" and ENV_VAR in env_names.__all__


@pytest.mark.parametrize("value", ["", "python", "native_philox", "rust"])
def test_any_set_value_raises_naming_the_variable(value):
    with pytest.raises(ValueError, match=ENV_VAR):
        reject_retired_selector({ENV_VAR: value})
    reject_retired_selector({})


def test_provenance_stamps_the_native_draw():
    rec = pb.poisson_backend_provenance()
    assert rec["rng"] == "philox4x32-10" and rec["radius_and_trim"] == "native"
    assert "extension_version" in rec


def _run(code: str, **extra: str) -> subprocess.CompletedProcess:
    environ = {k: v for k, v in os.environ.items() if k != ENV_VAR}
    environ.update(extra, SPECTRAMR_SUPPRESS_CLINICAL_WARNING="1")
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True, text=True, env=environ, timeout=300,
    )  # fmt: skip


def test_importing_with_the_retired_variable_set_raises():
    run = _run(
        "import spectramr.infrastructure.physics.sampling.mask_generator.poisson_backend",
        **{ENV_VAR: "python"},
    )
    assert run.returncode != 0 and ENV_VAR in run.stderr






_POOL = """
import torch, spectramr_io
from spectramr_io import masks
from spectramr.data.rep_mask_patterns import draw_rep_masks_2d
if PLANT:
    masks.poisson_disc(torch.ones(8, 8, dtype=torch.bool).numpy(), 1.0, 2, 0)
support = torch.ones(64, dtype=torch.bool)
draw_rep_masks_2d("poisson_disk", support, 64, acceleration=4.0, center_fraction=0.125,
                  mode="independent", keys=("k",))
spectramr_io.set_num_threads(1)
"""


@pytest.mark.parametrize("plant", [False, True])
def test_per_item_draws_never_start_the_rayon_pool(plant):
    run = _run(f"PLANT = {plant}\n" + _POOL)
    if plant:  # a batched call starts the pool, and the probe sees it
        assert run.returncode != 0 and "already initialised" in run.stderr
    else:
        assert run.returncode == 0, run.stderr
