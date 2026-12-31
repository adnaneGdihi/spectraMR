"""``infer --chain``: what a chain may hold, and a chain of two arms through the real pipeline."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch
import yaml

from spectramr.config.schemas.inference_chain import read_chain
from spectramr.core.seeding import SeedPlan, install_plan
from spectramr.domain.exceptions import ConfigurationError
from spectramr.pipelines import infer
from spectramr.pipelines.infer import open_model, run_inference_pipeline
from spectramr.pipelines.infer_chain import (
    begin_chain_run,
    check_chain,
    open_chain,
    refuse_beside_chain,
    resolve_chain,
)
from tests.unit.pipelines._tensor_arm import CPU, saved, tensor_arm
from tests.utils import h5_fixture as h5fx


def _stage(name: str, checkpoint: Path, **more) -> dict:
    domains = {"input_domain": "kspace", "output_domain": "kspace"}
    return {"name": name, "checkpoint": checkpoint.name, **domains, **more}


def _chain(tmp_path: Path, *stages: dict):
    path = tmp_path / "chain.yaml"
    path.write_text(yaml.safe_dump({"chain_version": "1", "stages": list(stages)}))
    return read_chain(path)


@pytest.fixture()
def arm(tmp_path):
    config, scans = tensor_arm(tmp_path)
    install_plan(SeedPlan.from_settings(config))
    return config, scans[0].parent


def _prediction(result: dict) -> torch.Tensor:
    (path,) = result["outputs"]
    with h5fx.File(path, "r") as f:
        (name,) = [k for k in f if f[k].ndim >= 3][:1]
        return torch.as_tensor(f[name][()])


def _run(config, scans, out, chain):
    first = chain.stages[0]
    loaded = open_chain(resolve_chain(chain, config), open_model, CPU)
    return run_inference_pipeline(
        None, first.checkpoint, scans, out, device="cpu", settings=config, chain=loaded
    )


def test_the_second_stage_reads_what_the_first_returned(arm, tmp_path, monkeypatch) -> None:
    config, scans = arm
    checkpoints = [saved(config, tmp_path / n / "run", seed) for seed, n in enumerate("ab")]
    stages = [
        _stage(n, c) | {"checkpoint": str(c.relative_to(tmp_path))}
        for n, c in zip(("one", "two"), checkpoints, strict=True)
    ]
    seen: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    original = infer._batch_predictor

    def spy(config, model, *args, **kwargs):
        predict = original(config, model, *args, **kwargs)

        def recorded(x, batch):
            out = predict(x, batch)
            seen.append((id(model), x.clone(), out.clone()))
            return out

        return recorded

    monkeypatch.setattr(infer, "_batch_predictor", spy)
    result = _run(config, scans, tmp_path / "out", _chain(tmp_path, *stages))

    assert len(seen) % 2 == 0 and seen[0][0] != seen[1][0]
    for first, second in zip(seen[::2], seen[1::2], strict=True):
        assert torch.equal(second[1], first[2])
    assert _prediction(result).abs().sum() > 0
    summary = json.loads((tmp_path / "out" / "run_summary.json").read_text())
    for record in (result["chain"], summary["chain"]):
        assert [r["name"] for r in record] == ["one", "two"]
        assert [Path(r["checkpoint"]) for r in record] == checkpoints
        assert all("adaptation" not in r for r in record)


def test_a_stage_may_adapt_its_own_weights(arm, tmp_path) -> None:
    config, scans = arm
    saved(config, tmp_path / "a")
    adapt = {"objective": "kspace_consistency", "steps": 2, "learning_rate": 1e-3}
    chain = _chain(
        tmp_path,
        _stage("one", tmp_path / "a") | {"checkpoint": "a/best.pt"},
        _stage("two", tmp_path / "a", adapt=adapt) | {"checkpoint": "a/best.pt"},
    )
    one, two = _run(config, scans, tmp_path / "out", chain)["chain"]
    assert "adaptation" not in one
    assert two["adaptation"]["items"] and two["adaptation"]["steps"] == 2


def test_declared_domains_are_checked_before_a_weight_is_read(arm, tmp_path) -> None:
    config, _ = arm
    path = saved(config, tmp_path / "a")
    path.write_bytes(b"no checkpoint")
    wrong = {"checkpoint": "a/best.pt", "output_domain": "image"}
    chain = _chain(
        tmp_path,
        _stage("one", path) | wrong,
        _stage("two", path) | {"checkpoint": "a/best.pt", "input_domain": "image"},
    )
    with pytest.raises(ConfigurationError, match="'one': output_domain is declared image"):
        resolve_chain(chain)


def test_stages_that_do_not_fit_are_refused(arm, tmp_path) -> None:
    config, _ = arm
    saved(config, tmp_path / "a")
    processing = config.data.processing.model_copy(update={"enable_kspace_normalization": False})
    data = config.data.model_copy(update={"processing": processing})
    saved(config.model_copy(update={"data": data}), tmp_path / "units")
    model = config.model.model_copy(update={"in_channels": 2, "out_channels": 2})
    saved(config.model_copy(update={"model": model}), tmp_path / "narrow")
    for name, reason in (("units", "normalize their data differently"), ("narrow", "8 channel")):
        chain = _chain(
            tmp_path,
            _stage("one", tmp_path) | {"checkpoint": "a/best.pt"},
            _stage("two", tmp_path) | {"checkpoint": f"{name}/best.pt"},
        )
        with pytest.raises(ConfigurationError, match=reason):
            resolve_chain(chain)


def test_an_option_of_a_single_arm_is_refused_beside_a_chain() -> None:
    refuse_beside_chain(acceleration=None)
    with pytest.raises(ConfigurationError, match="acceleration is of a single arm"):
        refuse_beside_chain(acceleration=4.0, contrast_idx=None)


def _pair(tmp_path: Path, config):
    saved(config, tmp_path / "a")
    return _chain(
        tmp_path, *(_stage(n, tmp_path) | {"checkpoint": "a/best.pt"} for n in ("one", "two"))
    )


def test_only_the_last_output_is_made_for_a_file(arm, tmp_path, monkeypatch) -> None:
    """A stage reads what the network before it returned, not its rescaled and clamped image."""
    from spectramr.infrastructure.inference.reconstruction_inference_strategy import (
        ReconstructionInferenceStrategy as Strategy,
    )

    config, scans = arm
    chain, raw, posts = _pair(tmp_path, config), [], []
    inner, post = Strategy.run_inference, Strategy.postprocess_output

    def run(self, x, **kwargs):
        raw.append((x.clone(), inner(self, x, **kwargs)))
        return raw[-1][1]

    def clamped(self, out, **kwargs):
        posts.append(out)
        return post(self, out, **kwargs).clamp(0.0, 1e-3)

    monkeypatch.setattr(Strategy, "run_inference", run)
    monkeypatch.setattr(Strategy, "postprocess_output", clamped)
    _run(config, scans, tmp_path / "out", chain)
    assert len(raw) == 2 * len(posts) > 0
    for (_, first), (second, _) in zip(raw[::2], raw[1::2], strict=True):
        assert torch.equal(first, second)


def test_every_stage_is_refused_what_infer_does_not_serve(arm, tmp_path) -> None:
    config, _ = arm
    found = resolve_chain(_pair(tmp_path, config), config)
    validation = config.validation.model_copy(update={"export_kspace": True})
    other = dataclasses.replace(
        found.last, config=config.model_copy(update={"validation": validation})
    )
    with pytest.raises(ConfigurationError, match=r"'two': validation\.export_kspace"):
        open_chain(dataclasses.replace(found, stages=(found.first, other)), open_model, CPU)


def test_stages_that_read_other_coils_are_refused(arm, tmp_path) -> None:
    config, _ = arm
    found = resolve_chain(_pair(tmp_path, config), config)
    whitening = config.data.coils.whitening.model_copy(update={"enabled": True})
    for update in ({"eval_keep": [0, 1]}, {"whitening": whitening}):
        coils = config.data.coils.model_copy(update=update)
        data = config.data.model_copy(update={"coils": coils})
        other = dataclasses.replace(found.last, config=config.model_copy(update={"data": data}))
        with pytest.raises(ConfigurationError, match="read different coils"):
            check_chain(dataclasses.replace(found, stages=(found.first, other)))


def test_a_chain_run_begins_with_the_settings_of_its_first_stage(arm, tmp_path) -> None:
    config, _ = arm
    _pair(tmp_path, config)
    asked = {}

    def begin(path, device, **more):
        asked.update(more)
        return config, CPU

    settings, device, chain = begin_chain_run(
        tmp_path / "chain.yaml", "cpu", begin, pipeline="predict"
    )
    assert settings is config is chain.first.config and device is CPU
    assert asked["pipeline"] == "predict" and asked["checkpoint_path"] == tmp_path / "a" / "best.pt"
    assert chain.last.opened.model is not chain.first.opened.model
