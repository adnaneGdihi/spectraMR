"""Tests for ``safe_torch_load`` and ``atomic_publish``.

Targets ``spectramr.shared.utils.safe_io``. The safe-load wrapper enforces
CPU map_location + ``weights_only=True`` (when supported), preventing
arbitrary code execution from a malicious checkpoint. ``atomic_publish``
guarantees crash safety via temp-file + rename.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from spectramr.shared.utils.safe_io import safe_torch_load

# ---------------------------------------------------------------------------
# safe_torch_load
# ---------------------------------------------------------------------------


def test_safe_torch_load_missing_file_raises(tmp_path: Path) -> None:
    """File-not-found surfaces as ``FileNotFoundError`` (not silent)."""
    with pytest.raises(FileNotFoundError):
        safe_torch_load(tmp_path / "absent.pt")


def test_safe_torch_load_round_trip_tensor(tmp_path: Path) -> None:
    """A tensor saved via ``torch.save`` round-trips correctly."""
    tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    f = tmp_path / "data.pt"
    torch.save(tensor, f)
    out = safe_torch_load(f)
    assert torch.equal(out, tensor)


def test_safe_torch_load_round_trip_state_dict(tmp_path: Path) -> None:
    """State-dict checkpoint round-trip works under ``weights_only=True``."""
    state = {"w": torch.zeros(4), "b": torch.ones(4)}
    f = tmp_path / "ckpt.pt"
    torch.save(state, f)
    loaded = safe_torch_load(f)
    assert isinstance(loaded, dict)
    assert torch.equal(loaded["w"], torch.zeros(4))
    assert torch.equal(loaded["b"], torch.ones(4))


def test_safe_torch_load_uses_cpu_map_location(tmp_path: Path) -> None:
    """``map_location='cpu'`` default places loaded tensors on CPU."""
    f = tmp_path / "cpu_default.pt"
    torch.save(torch.randn(4), f)
    loaded = safe_torch_load(f)
    assert loaded.device.type == "cpu"


def test_safe_torch_load_traversal_relative_path_rejected() -> None:
    """A relative path normalising to ``..`` is rejected."""
    with pytest.raises(ValueError, match="Unsafe relative path"):
        safe_torch_load("../../../etc/passwd")


def test_safe_torch_load_absolute_path_works(tmp_path: Path) -> None:
    """Absolute paths bypass the ``..`` guard (covered by FS permissions)."""
    f = tmp_path / "abs.pt"
    torch.save(torch.zeros(2), f)
    loaded = safe_torch_load(str(f.resolve()))
    assert torch.equal(loaded, torch.zeros(2))


# ---------------------------------------------------------------------------
# atomic_publish
# ---------------------------------------------------------------------------


class TestAtomicPublish:
    """The one temp-file-then-rename primitive every checkpoint writer uses."""

    def test_publishes_what_write_produced(self, tmp_path):
        from spectramr.shared.utils.safe_io import atomic_publish

        target = tmp_path / "sub" / "best.pt"
        atomic_publish(target, lambda tmp: Path(tmp).write_bytes(b"new"))
        assert target.read_bytes() == b"new"

    def test_failed_write_leaves_target_and_no_temp(self, tmp_path):
        from spectramr.shared.utils.safe_io import atomic_publish

        target = tmp_path / "best.pt"
        target.write_bytes(b"old")

        def boom(tmp: str) -> None:
            Path(tmp).write_bytes(b"half")
            raise RuntimeError("disk full")


        with pytest.raises(RuntimeError, match="disk full"):
            atomic_publish(target, boom)
        assert target.read_bytes() == b"old"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["best.pt"]


class TestAtomicPublishSuffix:
    """The temp file keeps the target's real suffix, so suffix-dispatching writers still work."""

    def test_nifti_round_trip_leaves_exactly_the_target(self, tmp_path):
        import numpy as np

        from spectramr.shared.utils.safe_io import atomic_publish
        from tests.utils import nifti_fixture as nii

        target = tmp_path / "sub" / "vol.nii.gz"
        data = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
        atomic_publish(target, lambda tmp: nii.save(nii.Nifti1Image(data, np.eye(4)), tmp))
        assert sorted(p.name for p in target.parent.iterdir()) == ["vol.nii.gz"]
        assert np.array_equal(np.asarray(nii.load(target).dataobj), data)

    def test_npz_round_trip_leaves_exactly_the_target(self, tmp_path):
        import numpy as np

        from spectramr.shared.utils.safe_io import atomic_publish

        target = tmp_path / "masks.npz"
        atomic_publish(target, lambda tmp: np.savez_compressed(tmp, a=np.arange(3)))
        assert sorted(p.name for p in tmp_path.iterdir()) == ["masks.npz"]
        with np.load(target) as z:
            assert z["a"].tolist() == [0, 1, 2]

    def test_temp_names_differ_across_calls_and_keep_the_suffix(self, tmp_path):
        from spectramr.shared.utils.safe_io import atomic_publish

        seen: list[str] = []

        def record(tmp: str) -> None:
            seen.append(tmp)
            Path(tmp).write_bytes(b"x")

        target = tmp_path / "best.pt"
        atomic_publish(target, record)
        atomic_publish(target, record)
        assert len(set(seen)) == 2
        assert all(Path(t).name.endswith(".pt") and Path(t).name != "best.pt" for t in seen)

    def test_raising_writer_keeps_previous_bytes_and_removes_temp(self, tmp_path):
        from spectramr.shared.utils.safe_io import atomic_publish

        target = tmp_path / "vol.nii.gz"
        target.write_bytes(b"previous generation")

        def torn(tmp: str) -> None:
            Path(tmp).write_bytes(b"half a gzip")
            raise OSError("killed mid-write")

        with pytest.raises(OSError, match="killed"):
            atomic_publish(target, torn)
        assert target.read_bytes() == b"previous generation"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["vol.nii.gz"]
