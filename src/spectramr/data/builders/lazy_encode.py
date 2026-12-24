"""Lazy-encode wrapper for stage-2 latent training (Phase 4f, Amendment H).

Wraps an inner Dataset so every yielded sample is passed through a frozen
stage-1 encoder (VAE / VQ-VAE) on access. The encoded latent is attached
to the returned dict under the configured ``latent_key`` while the raw
image remains under ``input`` for downstream losses.

Optional disk caching: when ``cache_dir`` is set, latents are persisted
on first encounter and reloaded on subsequent epochs, under
``cache_dir/<encoder_sha12>/`` so a retrained stage-1 checkpoint never
serves another encoder's latents.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from spectramr.config.schemas.data import LatentDiffusionConfigSchema
from spectramr.data.io_strategies import read_tensor_native
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.volume_map import ForwardsVolumeMap
from spectramr.shared.utils.safe_io import atomic_publish

logger = logging.getLogger(__name__)


__all__ = ["LazyEncodeWrapper"]


class LazyEncodeWrapper(ForwardsVolumeMap, Dataset):
    """Wrap an inner Dataset, encoding each sample on access.

    Args:
        inner: The underlying Dataset (yields plane Subject or dict).
        config: Populated :class:`LatentDiffusionConfigSchema`.
        encoder: Frozen encoder callable. Receives ``input`` tensor and
            returns the latent tensor. Loaded from
            ``config.stage1_checkpoint`` if not provided explicitly.
        device: Where to run the encoder. ``None`` means CPU, chosen
            explicitly and logged: the encoder runs inside DataLoader workers.
        num_workers: Worker processes of the loader that consumes this
            wrapper. A non-CPU ``device`` with ``num_workers > 0`` raises,
            since forked workers cannot re-initialise CUDA.

    The encoder is invoked under ``torch.no_grad()`` — gradient flows
    only through the stage-2 path that consumes the latent.

    Cache key: ``sha256(encoder identity, latent_key, file_id, index)``,
    where the encoder identity is the resolved ``stage1_checkpoint`` path,
    size and mtime. A sample without ``file_id``/``path`` cannot be keyed
    stably, so caching it raises instead of hashing the tensor shape.
    """

    def __init__(
        self,
        inner: Dataset,
        config: LatentDiffusionConfigSchema,
        encoder: Callable[[torch.Tensor], torch.Tensor] | None = None,
        device: torch.device | str | None = None,
        num_workers: int = 0,
    ):
        if not config.enabled:
            raise ValueError("LazyEncodeWrapper requires latent_diffusion.enabled=True.")
        self.inner = inner
        self.config = config
        self.device = _resolve_encoder_device(device, num_workers)
        self.encoder = encoder if encoder is not None else self._load_encoder()
        self.encoder_identity: str | None = None
        self.cache_dir: Path | None = None
        if config.cache_dir is not None:
            self.encoder_identity = _encoder_identity(config.stage1_checkpoint)
            self.cache_dir = Path(config.cache_dir) / self.encoder_identity[:12]
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.inner)

    def dry_iter(self) -> Any:
        """The inner dataset's stub shells: the queue sizes its epoch from them, never encoding."""
        return self.inner.dry_iter()

    def __getitem__(self, idx: int) -> Subject | dict[str, Any]:
        sample = self.inner[idx]

        # Locate the input tensor on the sample. Both plane Subject and
        # plain dict-style samples expose it under ``input``.
        input_tensor = self._extract_input(sample)
        cache_key = self._cache_key(sample, idx) if self.cache_dir is not None else None

        latent = self._load_cached(cache_key) if cache_key is not None else None
        if latent is None:
            with torch.no_grad():
                latent = self.encoder(input_tensor.to(self.device))
            if cache_key is not None:
                self._store_cached(cache_key, latent)

        # Attach the latent under the configured key.
        if isinstance(sample, Subject):
            sample[self.config.latent_key] = ScalarImage(tensor=latent.cpu())
        elif isinstance(sample, dict):
            sample[self.config.latent_key] = latent.cpu()
        else:
            raise TypeError(
                f"LazyEncodeWrapper expects inner samples to be plane Subject "
                f"or dict; got {type(sample).__name__}."
            )
        return sample

    # ── Helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_input(sample: Any) -> torch.Tensor:
        if isinstance(sample, Subject):
            img = sample.get("input")
            if img is None:
                raise KeyError("LazyEncodeWrapper expects 'input' on the inner Subject.")
            return img.data
        if isinstance(sample, dict):
            if "input" in sample:
                tensor = sample["input"]
                return tensor if isinstance(tensor, torch.Tensor) else torch.as_tensor(tensor)
            raise KeyError("LazyEncodeWrapper expects an 'input' key on the dict sample.")
        raise TypeError(f"Unsupported sample type for LazyEncodeWrapper: {type(sample).__name__}")

    def _cache_key(self, sample: Any, idx: int) -> str:
        file_id = None
        if isinstance(sample, (Subject, dict)):
            file_id = sample.get("file_id") or sample.get("path")
        if file_id is None:
            raise ValueError(
                "latent_diffusion.cache_dir is set but the inner sample exposes no "
                "'file_id' or 'path', so its latent cannot be keyed stably across "
                "runs or datasets. Unset latent_diffusion.cache_dir or use a dataset "
                "that stamps file_id."
            )
        slice_idx = sample.get("slice_idx", sample.get("slice_index"))
        sig = "|".join(
            str(part)
            for part in (self.encoder_identity, self.config.latent_key, file_id, slice_idx, idx)
        )
        return hashlib.sha256(sig.encode()).hexdigest()

    def _load_cached(self, key: str) -> torch.Tensor | None:
        if self.cache_dir is None:
            return None
        path = self.cache_dir / f"{key}.pt"
        if not path.exists():
            return None
        # A present but unreadable latent raises; re-encoding over it would hide a corrupt cache.
        try:
            return read_tensor_native(path)
        except Exception as e:
            raise RuntimeError(
                f"Cached latent {path} exists but cannot be read: {e}. "
                "Delete it to re-encode the sample."
            ) from e

    def _store_cached(self, key: str, latent: torch.Tensor) -> None:
        if self.cache_dir is None:
            return
        path = self.cache_dir / f"{key}.pt"
        atomic_publish(path, lambda tmp: torch.save(latent.cpu(), tmp))

    def _load_encoder(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """Lazily load the stage-1 checkpoint and freeze it.

        Returns a closure that runs the encoder on a single tensor.
        Subclasses can override this if the stage-1 checkpoint format
        requires different deserialization.
        """
        if self.config.stage1_checkpoint is None:
            raise ValueError("stage1_checkpoint must be set to load the encoder.")
        checkpoint_path = Path(self.config.stage1_checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"stage1_checkpoint not found at {checkpoint_path}")
        # Full nn.Module checkpoints need unpickling; weights_only would refuse them.
        state = torch.load(str(checkpoint_path), map_location=self.device, weights_only=False)
        # Two common checkpoint shapes:
        # 1) A full nn.Module saved via `torch.save(model, ...)`.
        # 2) A state_dict — caller must register the model class.
        if isinstance(state, torch.nn.Module):
            module = state.to(self.device)
            module.eval()
            for p in module.parameters():
                p.requires_grad_(False)
            return module
        raise ValueError(
            "LazyEncodeWrapper auto-loading supports only torch.save(module, ...) "
            "checkpoints. For state_dict checkpoints, pass an explicit ``encoder`` "
            "callable to LazyEncodeWrapper(...)."
        )


def _resolve_encoder_device(device: torch.device | str | None, num_workers: int) -> torch.device:
    if device is None:
        logger.info("[LazyEncodeWrapper] encoder device not given; encoding on CPU.")
        return torch.device("cpu")
    resolved = torch.device(device)
    if resolved.type != "cpu" and num_workers > 0:
        raise ValueError(
            f"LazyEncodeWrapper cannot run the encoder on {resolved} inside "
            f"{num_workers} DataLoader worker processes: forked workers cannot "
            "re-initialise CUDA. Encode on CPU (device=None/'cpu') or set "
            "num_workers=0."
        )
    return resolved


def _encoder_identity(stage1_checkpoint: str | None) -> str:
    """sha256 of the checkpoint's resolved path, size and mtime (one stat)."""
    if stage1_checkpoint is None:
        raise ValueError("latent_diffusion.cache_dir requires stage1_checkpoint to key the cache.")
    path = Path(stage1_checkpoint).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"latent_diffusion.cache_dir is set but stage1_checkpoint {path} does not "
            "exist, so the latent cache cannot be keyed to an encoder identity."
        )
    st = path.stat()
    return hashlib.sha256(f"{path}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
