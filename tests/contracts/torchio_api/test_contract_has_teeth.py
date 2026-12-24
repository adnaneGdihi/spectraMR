"""Planted violations: the contract suite must turn red on a defective implementation.

Each case writes a thin module that re-exports an implementation with ONE deliberate defect, points the
suite at it through TORCHIO_CONTRACT_IMPLS, and requires the matching test to fail. A contract
that has only ever passed proves nothing about the replacement it is meant to gate.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.contracts.torchio_api.conftest import PLANE

ROOT = Path(__file__).resolve().parents[3]
SUITE = Path(__file__).parent

_Z_SCALED = """
class ZNormalization(_tio.ZNormalization):
    def apply_transform(self, subject):
        out = super().apply_transform(subject)
        for image in self.get_images(out):
            image.set_data(image.data * 0.9)
        return out
"""

PLANTED = {
    "z_scaled": (
        "test_stock_transforms.py::test_z_normalization_uses_the_unbiased_standard_deviation",
        _Z_SCALED,
    ),
    "crop_ini_fin_swapped": (
        "test_stock_transforms.py::test_crop_takes_ini_fin_per_axis",
        """
class Crop(_tio.Crop):
    def __init__(self, cropping, **kwargs):
        if not isinstance(cropping, int):
            cropping = tuple(v for pair in zip(cropping[1::2], cropping[0::2]) for v in pair)
        super().__init__(cropping, **kwargs)
""",
    ),
    "copy_is_deep": (
        "test_subject_container.py::test_subject_copy_is_shallow_and_shares_images",
        """
import copy as _copy


class Subject(_tio.Subject):
    def copy(self):
        return _copy.deepcopy(self)
""",
    ),
    "location_dropped": (
        "test_grid_and_queue.py::test_batches_carry_image_dicts_with_data_and_a_location_tensor",
        """
LOCATION = "loc"
""",
    ),
    # Defects of an implementation drawing from its own streams: one per level the golden test
    # holds its cases at (frozen output, twin with torchio's draws, admissible own draw).
    "plane_znormalization_scaled": (
        "test_output_goldens.py::test_outputs_match_the_frozen_torchio_outputs"
        "[frozen:transform:ZNormalization]",
        _Z_SCALED,
    ),
    "plane_gamma_twin_perturbed": (
        "test_output_goldens.py::test_the_twin_with_torchios_draws_matches_the_frozen_output"
        "[twin-frozen:transform:RandomGamma]",
        """
import types as _types


class Gamma(_tio.transforms.Gamma):
    def apply_transform(self, subject):
        out = super().apply_transform(subject)
        for image in self.get_images(out):
            image.set_data(image.data * 1.01)
        return out


transforms = _types.SimpleNamespace(**{**vars(_tio.transforms), "Gamma": Gamma})
""",
    ),
    "plane_patch_location_shifted": (
        "test_output_goldens.py::test_the_implementations_own_draw_is_admissible"
        "[draw-admissible:sampler:UniformSampler:1x24x20x16:8x8x8:seed0]",
        """
import types as _types


class _Uniform(_tio.data.UniformSampler):
    def extract_patch(self, subject, index_ini):
        patch = super().extract_patch(subject, index_ini)
        patch[_tio.LOCATION] = patch[_tio.LOCATION] + 1
        return patch


data = _types.SimpleNamespace(**{**vars(_tio.data), "UniformSampler": _Uniform})
""",
    ),
}
BASE = (
    f"import {PLANE} as _tio\nfrom {PLANE} import *  # noqa: F403\n"
    f"from {PLANE} import data, draw_scope, transforms  # noqa: F401\n"
)


def _failing_id(target: str, module: str) -> str:
    """``test[module]`` or, for a case-parametrized test, ``test[module-case]``."""
    test, _, case = target.split("::")[1].partition("[")
    return f"{test}[{module}-{case}" if case else f"{test}[{module}]"


@pytest.mark.parametrize("name", sorted(PLANTED))
def test_planted_defect_turns_the_contract_red(name, tmp_path):
    target, body = PLANTED[name]
    module = f"planted_{name}"
    (tmp_path / f"{module}.py").write_text(BASE + body)
    inherited = os.environ.get("PYTHONPATH", "")
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": f"{tmp_path}:{ROOT / 'src'}:{ROOT}" + (f":{inherited}" if inherited else ""),
        "TORCHIO_CONTRACT_IMPLS": module,
        "HOME": str(tmp_path),
    }
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(SUITE / target.split("::")[0]),
            "-q",
            "-p",
            "no:cacheprovider",
            "-k",
            target.split("::")[1].partition("[")[0],
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
        check=False,
    )
    assert done.returncode != 0, f"defect {name!r} was not caught:\n{done.stdout[-600:]}"
    assert (
        f"FAILED tests/contracts/torchio_api/{target.split('::')[0]}::{_failing_id(target, module)}"
        in done.stdout
    )
