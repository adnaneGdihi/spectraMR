"""The chain file."""

from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from spectramr.config.schemas.inference_chain import InferenceChainConfig, read_chain


def _stage(name: str, **more) -> dict:
    domains = {"input_domain": "kspace", "output_domain": "kspace"}
    return {"name": name, "checkpoint": f"{name}.pt", **domains, **more}


def _chain(*stages: dict) -> dict:
    return {"chain_version": "1", "stages": list(stages)}


@pytest.mark.parametrize(
    ("stages", "reason"),
    [
        ([_stage("a")], "at least 2"),
        ([_stage("a"), _stage("a")], "repeat a name"),
        ([_stage("a"), _stage("b", input_domain="image")], "'a' returns kspace, and stage 'b'"),
        ([_stage("a"), _stage("b", part="stage:x")], "needs config and from_yaml"),
        ([_stage("a"), _stage("b", part="teacher")], "should match pattern"),
        ([_stage("a"), _stage("b", from_yaml=True)], "from_yaml needs config"),
        ([_stage("a"), _stage("b", input_domain="latent")], "'kspace' or 'image'"),
    ],
)
def test_a_chain_that_cannot_run_raises(stages, reason) -> None:
    with pytest.raises(ValidationError, match=reason):
        InferenceChainConfig.model_validate(_chain(*stages))


def test_paths_are_relative_to_the_chain_file_and_must_exist(tmp_path) -> None:
    path = tmp_path / "chain.yaml"
    path.write_text(yaml.safe_dump(_chain(_stage("a"), _stage("b"))))
    (tmp_path / "a.pt").touch()
    with pytest.raises(FileNotFoundError, match=r"stage 'b': no file .*b\.pt"):
        read_chain(path)
    (tmp_path / "b.pt").touch()
    assert [s.checkpoint for s in read_chain(path).stages] == [tmp_path / "a.pt", tmp_path / "b.pt"]
