"""Phase 4f Amendment H — LazyEncodeWrapper + schema."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from pydantic import ValidationError
from torch.utils.data import Dataset

from spectramr.config.schemas.data import (
    DataConfigSchema,
    LatentDiffusionConfigSchema,
)
import spectramr.data.plane as plane
from spectramr.data.builders.lazy_encode import LazyEncodeWrapper

# ── Schema validation ───────────────────────────────────────────────────────


def test_latent_diffusion_defaults_are_disabled() -> None:
    cfg = LatentDiffusionConfigSchema()
    assert cfg.enabled is False
    assert cfg.stage1_checkpoint is None
    assert cfg.latent_key == "latent"
    assert cfg.cache_dir is None


def test_latent_diffusion_enabled_requires_checkpoint() -> None:
    with pytest.raises(ValidationError, match="stage1_checkpoint"):
        LatentDiffusionConfigSchema(enabled=True)


def test_data_config_threads_latent_diffusion_block() -> None:
    cfg = DataConfigSchema(
        latent_diffusion={
            "enabled": True,
            "stage1_checkpoint": "/tmp/dummy.pt",
            "latent_key": "z",
        }
    )
    assert cfg.latent_diffusion.enabled is True
    assert cfg.latent_diffusion.latent_key == "z"


# ── LazyEncodeWrapper behavior ──────────────────────────────────────────────


class _ToyInnerDataset(Dataset):
    """Yields plane Subjects with an 'input' tensor."""

    def __init__(self, n: int = 4):
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> plane.Subject:
        t = torch.full((1, 4, 4, 2), float(idx))
        return plane.Subject(
            input=plane.ScalarImage(tensor=t),
            file_id=f"toy-{idx}",
        )


def _checkpoint(path: Path, payload: bytes) -> Path:
    path.write_bytes(payload)
    return path


def _identity_encoder(x: torch.Tensor) -> torch.Tensor:
    """Simplest possible encoder: pass-through."""
    return x


def test_lazy_encode_rejects_disabled_config() -> None:
    cfg = LatentDiffusionConfigSchema()  # disabled
    with pytest.raises(ValueError, match="enabled=True"):
        LazyEncodeWrapper(inner=_ToyInnerDataset(), config=cfg)


def test_lazy_encode_attaches_latent_to_subject() -> None:
    cfg = LatentDiffusionConfigSchema(
        enabled=True,
        stage1_checkpoint="/dummy",   # not loaded — we pass an explicit encoder
        latent_key="latent",
    )
    wrapper = LazyEncodeWrapper(
        inner=_ToyInnerDataset(),
        config=cfg,
        encoder=_identity_encoder,
    )
    s = wrapper[2]
    assert "latent" in s
    assert isinstance(s["latent"], plane.ScalarImage)
    # Identity encoder ⇒ latent equals input (modulo CPU move).
    assert torch.allclose(s["latent"].data, s["input"].data)


def test_lazy_encode_preserves_input_alongside_latent() -> None:
    """The wrapper must NOT replace ``input`` — downstream losses still need it."""
    cfg = LatentDiffusionConfigSchema(
        enabled=True,
        stage1_checkpoint="/dummy",
        latent_key="z",
    )
    wrapper = LazyEncodeWrapper(
        inner=_ToyInnerDataset(),
        config=cfg,
        encoder=_identity_encoder,
    )
    s = wrapper[0]
    assert "input" in s
    assert "z" in s


def test_lazy_encode_disk_cache_writes_and_reuses(tmp_path: Path) -> None:
    """First access writes the latent; second access reloads from disk."""
    cache_dir = tmp_path / "latent_cache"
    cfg = LatentDiffusionConfigSchema(
        enabled=True,
        stage1_checkpoint=str(_checkpoint(tmp_path / "enc.pt", b"enc")),
        cache_dir=str(cache_dir),
    )

    call_count = {"n": 0}

    def counting_encoder(x: torch.Tensor) -> torch.Tensor:
        call_count["n"] += 1
        return x

    wrapper = LazyEncodeWrapper(
        inner=_ToyInnerDataset(),
        config=cfg,
        encoder=counting_encoder,
    )
    # First access ⇒ one encoder call, latent persisted.
    _ = wrapper[1]
    assert call_count["n"] == 1
    cached_files = list(cache_dir.glob("*/*.pt"))
    assert len(cached_files) == 1
    assert cached_files[0].parent.name == wrapper.encoder_identity[:12]
    # Second access at the SAME index ⇒ cache hit, no extra encoder call.
    _ = wrapper[1]
    assert call_count["n"] == 1


def test_lazy_encode_len_passes_through() -> None:
    cfg = LatentDiffusionConfigSchema(
        enabled=True, stage1_checkpoint="/dummy"
    )
    inner = _ToyInnerDataset(n=7)
    wrapper = LazyEncodeWrapper(
        inner=inner, config=cfg, encoder=_identity_encoder
    )
    assert len(wrapper) == 7


# ── Cache key carries the encoder identity; device guard ────────────────────


def _cached_wrapper(tmp_path: Path, ckpt: Path) -> LazyEncodeWrapper:
    cfg = LatentDiffusionConfigSchema(
        enabled=True, stage1_checkpoint=str(ckpt), cache_dir=str(tmp_path / "cache")
    )
    return LazyEncodeWrapper(inner=_ToyInnerDataset(), config=cfg, encoder=_identity_encoder)


def test_key_changes_with_encoder(tmp_path: Path) -> None:
    """A retrained stage-1 checkpoint must not hit the previous encoder's latents."""
    a = _cached_wrapper(tmp_path, _checkpoint(tmp_path / "a.pt", b"stage1-a"))
    b = _cached_wrapper(tmp_path, _checkpoint(tmp_path / "b.pt", b"stage1-bb"))
    sample = _ToyInnerDataset()[1]
    assert a._cache_key(sample, 1) != b._cache_key(sample, 1)
    assert a.cache_dir != b.cache_dir


def test_overwritten_checkpoint_changes_key(tmp_path: Path) -> None:
    ckpt = _checkpoint(tmp_path / "enc.pt", b"v1")
    first = _cached_wrapper(tmp_path, ckpt)
    _checkpoint(ckpt, b"v2-retrained")
    second = _cached_wrapper(tmp_path, ckpt)
    assert first.encoder_identity != second.encoder_identity


def test_missing_file_id_refuses_to_cache(tmp_path: Path) -> None:
    class _NoFileId(_ToyInnerDataset):
        def __getitem__(self, idx: int) -> plane.Subject:
            return plane.Subject(input=plane.ScalarImage(tensor=torch.zeros(1, 4, 4, 2)))

    cfg = LatentDiffusionConfigSchema(
        enabled=True,
        stage1_checkpoint=str(_checkpoint(tmp_path / "enc.pt", b"enc")),
        cache_dir=str(tmp_path / "cache"),
    )
    wrapper = LazyEncodeWrapper(inner=_NoFileId(), config=cfg, encoder=_identity_encoder)
    with pytest.raises(ValueError, match="file_id"):
        wrapper[0]


def test_cache_with_missing_checkpoint_raises(tmp_path: Path) -> None:
    cfg = LatentDiffusionConfigSchema(
        enabled=True, stage1_checkpoint="/nonexistent/enc.pt", cache_dir=str(tmp_path)
    )
    with pytest.raises(FileNotFoundError, match="encoder identity"):
        LazyEncodeWrapper(inner=_ToyInnerDataset(), config=cfg, encoder=_identity_encoder)


def test_cuda_device_with_workers_refused() -> None:
    """torch.device("cuda:0") constructs without a GPU; the guard fires first."""
    cfg = LatentDiffusionConfigSchema(enabled=True, stage1_checkpoint="/dummy")
    with pytest.raises(ValueError, match="worker processes"):
        LazyEncodeWrapper(
            inner=_ToyInnerDataset(),
            config=cfg,
            encoder=_identity_encoder,
            device="cuda:0",
            num_workers=2,
        )


def test_cuda_device_without_workers_is_allowed() -> None:
    cfg = LatentDiffusionConfigSchema(enabled=True, stage1_checkpoint="/dummy")
    wrapper = LazyEncodeWrapper(
        inner=_ToyInnerDataset(), config=cfg, encoder=_identity_encoder, device="cuda:0"
    )
    assert wrapper.device == torch.device("cuda:0")


def test_default_device_is_explicit_cpu() -> None:
    cfg = LatentDiffusionConfigSchema(enabled=True, stage1_checkpoint="/dummy")
    wrapper = LazyEncodeWrapper(
        inner=_ToyInnerDataset(), config=cfg, encoder=_identity_encoder, num_workers=4
    )
    assert wrapper.device == torch.device("cpu")


def test_latent_cache_is_published_through_atomic_publish(tmp_path: Path, monkeypatch) -> None:
    """A DataLoader worker killed mid-save must not leave a torn latent under the final name."""
    from spectramr.data.builders import lazy_encode as mod
    from spectramr.shared.utils.safe_io import atomic_publish as real

    calls: list[Path] = []

    def spy(filepath, write):
        calls.append(Path(filepath))
        real(filepath, write)

    monkeypatch.setattr(mod, "atomic_publish", spy)
    ckpt = _checkpoint(tmp_path / "enc.pt", b"stage1")  # the cache is keyed to a real encoder
    cfg = LatentDiffusionConfigSchema(
        enabled=True, stage1_checkpoint=str(ckpt), cache_dir=str(tmp_path / "latents")
    )
    wrapper = LazyEncodeWrapper(inner=_ToyInnerDataset(), config=cfg, encoder=lambda x: x)
    _ = wrapper[1]
    assert len(calls) == 1 and calls[0].suffix == ".pt"
    assert calls[0].parent.parent == tmp_path / "latents"  # cache_dir/<encoder_sha12>/<key>.pt
    assert [p.name for p in calls[0].parent.iterdir()] == [calls[0].name]


def test_corrupt_cached_latent_raises_instead_of_reencoding(tmp_path) -> None:
    """An unreadable cache entry raises naming the file; it is not silently re-encoded."""
    from types import SimpleNamespace

    import pytest

    from spectramr.data.builders.lazy_encode import LazyEncodeWrapper

    (tmp_path / "key.pt").write_bytes(b"corrupt")
    fake = SimpleNamespace(cache_dir=tmp_path)
    with pytest.raises(RuntimeError, match=r"key\.pt"):
        LazyEncodeWrapper._load_cached(fake, "key")
