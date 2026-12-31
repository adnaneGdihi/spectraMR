"""Analyses run as a user runs them: files on disk, a YAML, ``spectramr analyse`` in this process."""

import json
from pathlib import Path

import numpy as np
import yaml

from spectramr.cli.app import main
from spectramr.data.plane.writers.service import WRITER
from spectramr.data.readers import read

AFFINE = np.diag([2.0, 2.0, 3.0, 1.0])


def nifti(folder: Path, name: str, array, affine=AFFINE, zooms=None) -> str:
    path = folder / f"{name}.nii.gz"
    WRITER.write_volume(path, np.asarray(array), affine, zooms=zooms, units="mm")
    return str(path)


def text(folder: Path, name: str, content: str) -> str:
    (folder / name).write_text(content)
    return str(folder / name)


def config(folder: Path, inputs: dict, steps: list) -> Path:
    path = folder / "analysis.yaml"
    body = {"analysis": {"output": str(folder / "out"), "inputs": inputs, "steps": steps}}
    path.write_text(yaml.safe_dump(body, sort_keys=False))
    return path


def analyse(
    folder: Path, inputs: dict, steps: list, *flags: str, device: str | None = "cpu"
) -> "Result":
    path = config(folder, inputs, steps)
    chosen = [] if device is None else ["--device", device]
    code = main(["analyse", "--config", str(path), *chosen, *flags])
    return Result(folder / "out", code)


class Result:
    def __init__(self, root: Path, code: int) -> None:
        self.root, self.code = root, code

    def image(self, ref: str) -> np.ndarray:
        return read(self.path(ref, ".nii.gz")).array.numpy()

    def affine(self, ref: str) -> np.ndarray:
        return np.asarray(read(self.path(ref, ".nii.gz")).attrs["affine"])

    def json(self, ref: str) -> dict:
        return json.loads(self.path(ref, ".json").read_text())

    def table(self, ref: str) -> dict[str, list[str]]:
        rows = [r.split("\t") for r in self.path(ref, ".tsv").read_text().splitlines()]
        return {name: [r[i] for r in rows[1:]] for i, name in enumerate(rows[0])}

    def column(self, ref: str, name: str) -> np.ndarray:
        return np.asarray(self.table(ref)[name], dtype=float)

    def path(self, ref: str, suffix: str) -> Path:
        step, output = ref.split(".")
        return self.root / step / f"{output}{suffix}"

    @property
    def provenance(self) -> dict:
        return json.loads((self.root / "provenance.json").read_text())
