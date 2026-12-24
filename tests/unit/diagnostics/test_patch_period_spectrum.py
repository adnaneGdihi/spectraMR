"""The patch-period spectrum CLI on a synthetic directory shaped like ``spectramr infer`` output."""

from __future__ import annotations

import importlib.util
import json
import pathlib

import numpy as np
import pytest
import torch

from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[3]
    / "scripts"
    / "diagnostics"
    / "patch_period_spectrum.py"
)
N, PATCH, DEPTH = 64, 4, 3


def _load():
    spec = importlib.util.spec_from_file_location("patch_period_spectrum", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _object(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(N) - N // 2, torch.arange(N) - N // 2, indexing="ij")
    tex = ifft2c(
        fft2c(torch.randn(N, N, generator=g).to(torch.complex64))
        * torch.exp(-(xx**2 + yy**2) / 50.0)
    ).real
    support = ((xx / 20.0) ** 2 + (yy / 25.0) ** 2 < 1).float()
    return (support * (1.0 + 0.5 * tex / tex.std())).to(torch.complex64)


def _head_gain() -> torch.Tensor:
    h = torch.ones(PATCH, PATCH)
    h[0, :] -= 0.1
    h[-1, :] -= 0.1
    h[:, 0] -= 0.1
    h[:, -1] -= 0.1
    return h.repeat(N // PATCH, N // PATCH)


def _write(directory: pathlib.Path, name: str, slices: list[torch.Tensor]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.save(
        directory / name, torch.stack(slices, dim=-1)[None].numpy().astype(np.float32)
    )  # (C, H, W, D)


@pytest.fixture()
def infer_tree(tmp_path: pathlib.Path) -> pathlib.Path:
    objects = [_object(s) for s in range(DEPTH)]
    g = torch.Generator().manual_seed(9)
    refs = [o.abs() for o in objects]
    patched = [ifft2c(fft2c(o) * _head_gain()).abs() for o in objects]
    white = [r + 0.02 * torch.randn(N, N, generator=g) for r in refs]
    for arm, preds in (("patch", patched), ("white", white)):
        _write(tmp_path / arm, "vol_a.npy", preds)
        (tmp_path / arm / "inference_index.json").write_text("{}", encoding="utf-8")
    _write(tmp_path / "ref", "vol_a.npy", refs)
    return tmp_path


def test_cli_separates_a_patch_head_from_white_error(infer_tree: pathlib.Path) -> None:
    out = infer_tree / "summary.json"
    argv = [
        "--arm",
        f"patch={infer_tree / 'patch'}",
        "--arm",
        f"white={infer_tree / 'white'}",
        "--reference-dir",
        str(infer_tree / "ref"),
        "--patch",
        str(PATCH),
        "--out",
        str(out),
    ]
    assert _load().main(argv) == 0
    summary = json.loads(out.read_text(encoding="utf-8"))
    patch, white = summary["patch"], summary["white"]
    assert patch["volumes"] == white["volumes"] == 1
    assert patch["slices"] == DEPTH
    assert white["modulation_mean"] < 1.5 * white["floor"]
    assert patch["modulation_mean"] > 1.5 * white["modulation_mean"]
    assert patch["ghost_ratio_mean"] > 1e-4


def test_cli_refuses_a_prediction_without_its_reference(infer_tree: pathlib.Path) -> None:
    (infer_tree / "ref" / "vol_a.npy").unlink()
    argv = [
        "--arm",
        f"patch={infer_tree / 'patch'}",
        "--reference-dir",
        str(infer_tree / "ref"),
        "--patch",
        "4",
    ]
    with pytest.raises(FileNotFoundError, match="No reference"):
        _load().main(argv)


def test_cli_refuses_a_patch_that_does_not_tile_the_slice(infer_tree: pathlib.Path) -> None:
    argv = [
        "--arm",
        f"patch={infer_tree / 'patch'}",
        "--reference-dir",
        str(infer_tree / "ref"),
        "--patch",
        "5",
    ]
    with pytest.raises(ValueError, match="does not tile"):
        _load().main(argv)


def test_cli_refuses_volumes_of_different_slice_sizes(infer_tree: pathlib.Path) -> None:
    small = [torch.ones(N // 2, N // 2) for _ in range(DEPTH)]
    _write(infer_tree / "patch", "vol_b.npy", small)
    _write(infer_tree / "ref", "vol_b.npy", small)
    argv = [
        "--arm",
        f"patch={infer_tree / 'patch'}",
        "--reference-dir",
        str(infer_tree / "ref"),
        "--patch",
        "4",
    ]
    with pytest.raises(ValueError, match="differ in H x W"):
        _load().main(argv)


# ── complex k-space export path ──────────────────────────────────────────────


def _filled_object(seed: int) -> torch.Tensor:
    """Positive everywhere, so an error in quadrature with it barely moves the magnitude."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(N) - N // 2, torch.arange(N) - N // 2, indexing="ij")
    tex = ifft2c(
        fft2c(torch.randn(N, N, generator=g).to(torch.complex64))
        * torch.exp(-(xx**2 + yy**2) / 50.0)
    ).real
    return (1.0 + 0.3 * tex / tex.std()).to(torch.complex64)


def _quadrature_head() -> torch.Tensor:
    """A real, even p-periodic pattern: its image is a real comb, i.e. in quadrature when x i."""
    q = torch.zeros(PATCH, PATCH)
    q[0, :] = 1.0
    q[:, 0] = 1.0
    return q.repeat(N // PATCH, N // PATCH).to(torch.complex64)


def _export(root: pathlib.Path, arm: str, preds, refs, mask: torch.Tensor) -> pathlib.Path:
    from spectramr.data.plane.writers.kspace_export import KSpaceVolumeExporter

    exporter = KSpaceVolumeExporter(root / arm, {"export_kspace": True})
    for s, (p, r) in enumerate(zip(preds, refs, strict=True)):
        exporter.add("R8", "vol_a", s, p[None].numpy(), r[None].numpy(), mask.numpy(), {})
    exporter.finish()
    return root / arm / "R8"


@pytest.fixture()
def quadrature_tree(tmp_path: pathlib.Path) -> dict[str, pathlib.Path]:
    """A p-periodic error in quadrature with the object, beside white error of equal level."""
    eps = sigma = 0.01
    g = torch.Generator().manual_seed(9)
    objects = [_filled_object(s) for s in range(DEPTH)]
    refs = [fft2c(o) for o in objects]
    noise = [
        sigma * torch.complex(torch.randn(N, N, generator=g), torch.randn(N, N, generator=g))
        for _ in objects
    ]
    patched = [r + 1j * eps * _quadrature_head() + n for r, n in zip(refs, noise, strict=True)]
    white = [r + n for r, n in zip(refs, noise, strict=True)]
    full = torch.ones(N, N, dtype=torch.bool)
    out = {
        "c_patch": _export(tmp_path / "exp", "patch", patched, refs, full),
        "c_white": _export(tmp_path / "exp", "white", white, refs, full),
    }
    for arm, preds in (("patch", patched), ("white", white)):
        _write(tmp_path / "mag" / arm, "vol_a.npy", [ifft2c(k).abs() for k in preds])
        out[f"m_{arm}"] = tmp_path / "mag" / arm
    _write(tmp_path / "mag" / "ref", "vol_a.npy", [o.abs() for o in objects])
    out["ref"] = tmp_path / "mag" / "ref"
    out["root"] = tmp_path
    return out


def test_the_complex_export_catches_a_quadrature_head_the_magnitude_proxy_misses(
    quadrature_tree: dict[str, pathlib.Path],
) -> None:
    t, mod = quadrature_tree, _load()
    exported = mod.main(
        ["--arm", f"patch={t['c_patch']}", "--arm", f"white={t['c_white']}", "--patch",
         str(PATCH), "--out", str(t["root"] / "c.json")]
    )
    proxy = mod.main(
        ["--arm", f"patch={t['m_patch']}", "--arm", f"white={t['m_white']}", "--reference-dir",
         str(t["ref"]), "--patch", str(PATCH), "--out", str(t["root"] / "m.json")]
    )
    assert exported == proxy == 0
    c = json.loads((t["root"] / "c.json").read_text(encoding="utf-8"))
    m = json.loads((t["root"] / "m.json").read_text(encoding="utf-8"))
    assert c["patch"]["source"] == "complex" and m["patch"]["source"] == "magnitude"
    assert c["patch"]["slices"] == DEPTH  # one coil
    # Measured at this construction: complex 0.209 vs 0.054; magnitude 0.0700 vs 0.0704.
    assert c["patch"]["modulation_mean"] > 3.0 * c["white"]["modulation_mean"]
    assert m["patch"]["modulation_mean"] < 1.1 * m["white"]["modulation_mean"]
    assert c["white"]["modulation_mean"] < 1.5 * c["white"]["floor"]
    assert c["patch"]["mask_null_modulation_mean"] == 0.0  # fully measured: nothing unmeasured


def test_an_equispaced_mask_lifts_the_mask_null_above_the_floor(tmp_path: pathlib.Path) -> None:
    """Lines every 2 with p = 4: white error on the unmeasured support alone reads periodic."""
    refs = [fft2c(_filled_object(s)) for s in range(DEPTH)]
    equispaced = torch.zeros(N, N, dtype=torch.bool)
    equispaced[:, ::2] = True
    g = torch.Generator().manual_seed(3)
    scattered = torch.zeros(N, N, dtype=torch.bool)
    scattered[:, torch.randperm(N, generator=g)[: N // 2]] = True
    rungs = {
        "eq": _export(tmp_path, "eq", refs, refs, equispaced),
        "rand": _export(tmp_path, "rand", refs, refs, scattered),
    }
    mod = _load()
    out = {name: mod.measure_export(d, PATCH) for name, d in rungs.items()}
    assert out["eq"]["mask_null_modulation_mean"] > 5.0 * out["eq"]["floor"]
    assert out["rand"]["mask_null_modulation_mean"] < out["eq"]["mask_null_modulation_mean"] / 2


def test_cli_refuses_to_mix_exports_with_magnitude_volumes(
    quadrature_tree: dict[str, pathlib.Path],
) -> None:
    t, mod = quadrature_tree, _load()
    with pytest.raises(ValueError, match="Refusing to mix"):
        mod.main(["--arm", f"a={t['c_patch']}", "--arm", f"b={t['m_patch']}", "--reference-dir",
                  str(t["ref"]), "--patch", str(PATCH)])
    with pytest.raises(ValueError, match="carries its target"):
        mod.main(["--arm", f"a={t['c_patch']}", "--reference-dir", str(t["ref"]), "--patch",
                  str(PATCH)])
    with pytest.raises(ValueError, match="need --reference-dir"):
        mod.main(["--arm", f"b={t['m_patch']}", "--patch", str(PATCH)])
