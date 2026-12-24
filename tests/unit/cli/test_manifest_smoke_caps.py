"""Smoke caps on warm-ups, the upstream-checkpoint redirect and the stage-2 skip."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import spectramr.cli.manifest_dispatch as md
from spectramr.cli.manifest_dispatch import compute_iter_cap_overrides


def _cfg(tmp_path: Path, body: str, name: str = "cfg.yaml") -> Path:
    p = tmp_path / name
    p.write_text(body)
    return p


class _FakeRun:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, cmd, *args, **kwargs):
        self.calls.append(list(cmd))

        class _Done:
            returncode = 0

        return _Done()


def _smoke_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cfg_text: str,
    peers: tuple[str, ...] = (),
):
    """Dispatch index 0 of a manifest holding the arm and any ``peers`` (upstream arms)."""
    cfg = _cfg(tmp_path, cfg_text, name="arm.yaml")
    peer_paths = [str(_cfg(tmp_path, t, name=f"peer{i}.yaml")) for i, t in enumerate(peers)]
    man = tmp_path / "m.txt"
    man.write_text("".join(f"{p}\n" for p in [str(cfg), *peer_paths]))
    # Import the heavy modules first: h5py imports `platform`, which shells out through
    # the global subprocess.run that this helper replaces.
    import spectramr.infrastructure.validation  # noqa: F401

    fake = _FakeRun()
    monkeypatch.setattr(md.subprocess, "run", fake)
    rc = md._dispatch(
        manifest=str(man),
        index=0,
        train_iters=3,
        resume=False,
        no_audit=True,
        dispatch_dir=str(tmp_path / "d"),
        dry_run=False,
        prod=False,
        output_base=None,
    )
    return rc, fake


@pytest.fixture(autouse=True)
def _scoped_snapshot_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    from spectramr.core.env_names import SPECTRAMR_DISPATCH_SNAPSHOT_RECORD

    monkeypatch.setenv(SPECTRAMR_DISPATCH_SNAPSHOT_RECORD, "")


def test_smoke_caps_the_scheduler_warmup_below_the_optimizer_steps(tmp_path: Path) -> None:
    """Planted: 3500 warm-up steps against 25 optimizer steps must not reach the scheduler."""
    from spectramr.infrastructure.training.scheduler_resolution import (
        _run_length_in_scheduler_steps,
    )

    cfg = _cfg(
        tmp_path,
        "training:\n  max_iterations: 500000\n"
        "optimization:\n  gradient:\n    accumulation_steps: 4\n"
        "  scheduler:\n    type: warmup_cosine\n    warmup_steps: 3500\n",
    )
    overrides, messages = compute_iter_cap_overrides(cfg, 100)
    assert "optimization.scheduler.warmup_steps=6" in overrides
    assert any("capping scheduler warm-up 3500->6" in m for m in messages)
    with pytest.raises(Exception, match="warmup_steps=3500"):
        _run_length_in_scheduler_steps("cosine_annealing", "T_max", 100, 4, 3500)
    assert _run_length_in_scheduler_steps("cosine_annealing", "T_max", 100, 4, 6) > 0


def test_scheduler_warmup_is_rewritten_in_every_declared_home(tmp_path: Path) -> None:
    cfg = _cfg(
        tmp_path,
        "training:\n  max_iterations: 500000\n"
        "optimization:\n  warmup_steps: 3500\n"
        "  lr_scheduler_kwargs:\n    warmup_steps: 3500\n",
    )
    overrides, _ = compute_iter_cap_overrides(cfg, 100)
    # No accumulation declared: 100 optimizer steps, a quarter of which is 25.
    assert "optimization.warmup_steps=25" in overrides
    assert "optimization.lr_scheduler_kwargs.warmup_steps=25" in overrides


def test_an_undeclared_scheduler_is_not_given_a_warmup(tmp_path: Path) -> None:
    cfg = _cfg(
        tmp_path,
        "training:\n  max_iterations: 500000\noptimization:\n  gradient:\n    accumulation_steps: 4\n",
    )
    overrides, _ = compute_iter_cap_overrides(cfg, 100)
    assert not any("warmup_steps" in o for o in overrides)


def test_smoke_opens_the_loss_warmup_gate_even_when_the_key_is_absent(tmp_path: Path) -> None:
    """Planted: the schema default (1000) gates an L1-only arm to zero at smoke length."""
    cfg = _cfg(tmp_path, "training:\n  max_iterations: 500000\nlosses:\n  image_losses: [l1]\n")
    overrides, messages = compute_iter_cap_overrides(cfg, 100)
    assert "losses.reconstruction.warmup_iterations=0" in overrides
    assert any("unset->0" in m for m in messages)


def test_a_loss_warmup_already_zero_is_left_alone(tmp_path: Path) -> None:
    cfg = _cfg(
        tmp_path,
        "training:\n  max_iterations: 500000\nlosses:\n  reconstruction:\n    warmup_iterations: 0\n",
    )
    overrides, _ = compute_iter_cap_overrides(cfg, 100)
    assert not any("warmup_iterations" in o for o in overrides)


def test_smoke_redirects_a_model_checkpoint_path_to_the_upstream_smoke_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    upstream = tmp_path / "res/exp_06_mae__smoke/checkpoints"
    upstream.mkdir(parents=True)
    (upstream / "best.safetensors").write_bytes(b"")
    rc, fake = _smoke_dispatch(
        tmp_path,
        monkeypatch,
        "training:\n  output_dir: out/mae_probe\nmodel:\n"
        "  checkpoint_path: res/exp_06_mae/checkpoints/best.safetensors\n",
        peers=("training:\n  output_dir: res/exp_06_mae\n",),
    )
    joined = " ".join(next(c for c in fake.calls if "train" in c))
    assert rc == 0
    assert "model.checkpoint_path=res/exp_06_mae__smoke/checkpoints/best.safetensors" in joined


def test_a_checkpoint_from_outside_the_manifest_keeps_its_production_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Planted: no producer in the manifest, so the smoke reads the production checkpoint.

    Redirecting it to a smoke run nobody writes made every such arm skip forever.
    """
    rc, fake = _smoke_dispatch(
        tmp_path,
        monkeypatch,
        "training:\n  output_dir: out/mae_probe\nmodel:\n"
        "  checkpoint_path: res/exp_06_mae/checkpoints/best.safetensors\n",
    )
    joined = " ".join(next(c for c in fake.calls if "train" in c))
    assert rc == 0
    assert "model.checkpoint_path=res/exp_06_mae/checkpoints/best.safetensors" not in joined
    assert "res/exp_06_mae__smoke" not in joined


def test_a_stage2_smoke_without_its_upstream_smoke_checkpoint_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Planted: a missing in-manifest upstream smoke checkpoint is a reported skip, not a crash."""
    rc, fake = _smoke_dispatch(
        tmp_path,
        monkeypatch,
        "training:\n  output_dir: out/s2\nmodel:\n  warm_start:\n"
        "    vae_checkpoint_path: res/s1/checkpoints/best.safetensors\n",
        peers=("training:\n  output_dir: res/s1\n",),
    )
    assert rc == 0
    assert not any("train" in c for c in fake.calls)
    assert "[SKIP-UPSTREAM]" in capsys.readouterr().err


def test_manifest_levels_put_each_upstream_one_level_below_its_consumer(tmp_path: Path) -> None:
    """Planted: a chain a -> b -> c must land in three levels, in that order."""
    a = _cfg(tmp_path, "training:\n  output_dir: res/a\n", name="a.yaml")
    b = _cfg(
        tmp_path,
        "training:\n  output_dir: res/b\nmodel:\n  checkpoint_path: res/a/checkpoints/best.safetensors\n",
        name="b.yaml",
    )
    c = _cfg(
        tmp_path,
        "training:\n  output_dir: res/c\nmodel:\n  checkpoint_path: res/b/checkpoints/best.safetensors\n",
        name="c.yaml",
    )
    free = _cfg(tmp_path, "training:\n  output_dir: res/free\n", name="free.yaml")
    levels = md.manifest_levels([str(c), str(b), str(a), str(free)])
    assert levels == [[str(a), str(free)], [str(b)], [str(c)]]


def test_split_manifest_writes_one_file_per_level(tmp_path: Path, capsys) -> None:
    a = _cfg(tmp_path, "training:\n  output_dir: res/a\n", name="a.yaml")
    b = _cfg(
        tmp_path,
        "training:\n  output_dir: res/b\nmodel:\n  checkpoint_path: res/a/checkpoints/best.safetensors\n",
        name="b.yaml",
    )
    man = tmp_path / "m.txt"
    man.write_text(f"{b}\n{a}\n")
    out = tmp_path / "levels"
    out.mkdir()
    assert md.main(["--split-manifest", str(man), str(out)]) == 0
    assert (out / "level0.txt").read_text() == f"{a}\n"
    assert (out / "level1.txt").read_text() == f"{b}\n"
    # A level-1 arm must still see its level-0 producer, or its smoke reads the
    # production checkpoint instead of the upstream smoke run.
    assert md.manifest_output_dirs(md.manifest_entries(out / "level1.txt")) == {"res/b": str(b)}
    assert md.smoke_producers(out / "level1.txt") == {"res/a": str(a), "res/b": str(b)}
    cfg = yaml.safe_load(Path(b).read_text())
    redirected = md.smoke_upstream_path(
        cfg, "model.checkpoint_path", md.smoke_producers(out / "level1.txt")
    )
    assert str(redirected) == "res/a__smoke/checkpoints/best.safetensors"


def test_smoke_producers_ignore_an_unrelated_full_manifest(tmp_path: Path) -> None:
    """A stale sidecar that does not contain this manifest's arms is not its unsplit list."""
    a = _cfg(tmp_path, "training:\n  output_dir: res/a\n", name="a.yaml")
    other = _cfg(tmp_path, "training:\n  output_dir: res/o\n", name="o.yaml")
    (tmp_path / "m.txt").write_text(f"{a}\n")
    (tmp_path / md.FULL_MANIFEST_NAME).write_text(f"{other}\n")
    assert md.smoke_producers(tmp_path / "m.txt") == {"res/a": str(a)}


def test_order_upstream_first_puts_a_stage2_arm_after_its_stage1(tmp_path: Path) -> None:
    s1 = _cfg(tmp_path, "training:\n  output_dir: res/s1\n", name="s1.yaml")
    s2 = _cfg(
        tmp_path,
        "training:\n  output_dir: res/s2\nmodel:\n  warm_start:\n"
        "    vae_checkpoint_path: res/s1/checkpoints/best.safetensors\n",
        name="s2.yaml",
    )
    assert md.order_upstream_first([str(s2), str(s1)]) == [str(s1), str(s2)]


def test_order_upstream_first_refuses_a_cycle(tmp_path: Path) -> None:
    a = _cfg(
        tmp_path,
        "training:\n  output_dir: res/a\nmodel:\n  checkpoint_path: res/b/checkpoints/best.safetensors\n",
        name="a.yaml",
    )
    b = _cfg(
        tmp_path,
        "training:\n  output_dir: res/b\nmodel:\n  checkpoint_path: res/a/checkpoints/best.safetensors\n",
        name="b.yaml",
    )
    with pytest.raises(ValueError, match="cycle"):
        md.order_upstream_first([str(a), str(b)])
