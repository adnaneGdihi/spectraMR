"""The synthetic arms declare their transforms by registered name.

``data.custom_transforms`` and ``data.augmentation.custom_transforms`` were
never read, so the entries were discarded and the arms trained without the
transform. Both spellings now refuse to load.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")

from spectramr.config.settings import TrainingSettings

REPO = Path(__file__).resolve().parents[4]
SLICE_PROFILE_ARM = REPO / "experiments/inprogress/multi_contrast/exp_slice_profile_sr.yaml"


def test_slice_profile_arm_declares_its_transform() -> None:
    cfg = TrainingSettings.from_yaml(str(SLICE_PROFILE_ARM))
    assert [spec.name for spec in cfg.data.processing.transforms] == ["slice_profile"]


@pytest.mark.parametrize(
    ("block_path", "planted_key"),
    [
        (("data",), "custom_transforms"),
        (("data", "augmentation"), "custom_transforms"),
    ],
)
def test_retired_custom_transforms_key_raises(tmp_path: Path, block_path, planted_key) -> None:
    doc = yaml.safe_load(SLICE_PROFILE_ARM.read_text())
    node = doc
    for part in block_path:
        node = node.setdefault(part, {})
    node[planted_key] = [{"name": "slice_profile"}]
    planted = tmp_path / "planted.yaml"
    planted.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match=planted_key):
        TrainingSettings.from_yaml(str(planted))
