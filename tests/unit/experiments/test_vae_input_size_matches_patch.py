"""The VAE encoder refuses an image that is not ``input_size``; every arm declares its patch size."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from tests.utils.corpus import tracked_yamls

_ROOT = Path(__file__).resolve().parents[3] / "experiments"
_VAE = re.compile(r"^\s*model_type:\s*vae\s*$", re.MULTILINE)


def test_every_vae_arm_declares_its_patch_size_as_input_size() -> None:
    checked, wrong = 0, []
    for path in tracked_yamls(_ROOT):
        text = path.read_text()
        if not _VAE.search(text):
            continue
        cfg = yaml.safe_load(text)
        size = (cfg["model"].get("model_kwargs") or {}).get("input_size")
        data = cfg["data"]
        patch = data.get("patch_size") or (data.get("sampling") or {}).get("patch_size")
        if size is None or patch is None:
            continue
        checked += 1
        if list(patch[:2]) != [size, size]:
            wrong.append((path.name, size, patch))
    assert checked
    assert not wrong
