"""The writer lays a trace out as a manifest, one PNG per stage tensor and an overview."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from spectramr.core import snapshot_trace as st
from spectramr.core.snapshot_trace import View
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.snapshot.writer import (
    MANIFEST,
    OVERVIEW,
    TENSORS,
    TraceWriter,
)
from tests.utils.png_fixture import open_png

pytestmark = pytest.mark.unit


def _image() -> torch.Tensor:
    y, x = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 32), indexing="ij")
    return ((x**2 + y**2) < 0.5).float().view(1, 1, 32, 32)


def _trace() -> st.SnapshotTrace:
    img = _image()
    k = fft2c(img.to(torch.complex64))
    trace = st.SnapshotTrace(phase="train", step=7)
    with st.active(trace):
        st.record(
            "batch",
            "input_raw",
            {"input": k},
            views={"input": View(kspace=True, authoritative=True)},
        )
        st.record("model", "output[generator]", {"out": img})
        st.record("batch", "maps", {"coil_maps": torch.rand(1, 4, 32, 32)})
    return trace


def test_manifest_lists_stages_in_recording_order(tmp_path) -> None:
    out = TraceWriter(tmp_path).write(_trace(), {"strategy": "X"})
    assert out == tmp_path / "train" / "step_000007"
    m = json.loads((out / MANIFEST).read_text())
    assert m["strategy"] == "X" and m["step"] == 7
    assert [(s["group"], s["name"]) for s in m["stages"]] == [
        ("batch", "input_raw"),
        ("model", "output[generator]"),
        ("batch", "maps"),
    ]
    entry = m["stages"][0]["tensors"][0]
    assert entry["view"]["kspace"] and entry["is_complex"]
    assert (tmp_path / entry["png"][0]).is_file()
    assert (out / OVERVIEW).is_file()


def test_the_overview_figure_is_drawn_by_the_reporting_package() -> None:
    from spectramr.infrastructure.training.snapshot import writer

    assert not hasattr(writer, "_overview")
    assert "savefig" not in Path(writer.__file__).read_text()


def test_unchanged_coil_maps_are_written_once(tmp_path) -> None:
    maps = torch.rand(1, 4, 16, 16)
    writer = TraceWriter(tmp_path)
    pngs = []
    for step in (1, 2):
        trace = st.SnapshotTrace(phase="train", step=step)
        with st.active(trace):
            st.record("batch", "input_raw", {"coil_maps": maps})
        out = writer.write(trace, {})
        pngs.append(json.loads((out / MANIFEST).read_text())["stages"][0]["tensors"][0]["png"])
    assert pngs[0] == pngs[1]
    assert len(list(tmp_path.rglob("*coil_maps*.png"))) == 1


def test_complex_coil_maps_differing_only_in_phase_are_drawn_separately(tmp_path, recwarn) -> None:
    real = torch.rand(1, 4, 16, 16)
    imag = torch.rand(1, 4, 16, 16)
    writer = TraceWriter(tmp_path)
    for step, maps in ((1, torch.complex(real, imag)), (2, torch.complex(real, 2 * imag))):
        trace = st.SnapshotTrace(phase="train", step=step)
        with st.active(trace):
            st.record("batch", "input_raw", {"coil_maps": maps})
        writer.write(trace, {})
    assert len(list(tmp_path.rglob("*coil_maps*.png"))) == 2
    assert not [w for w in recwarn if "discards the imaginary part" in str(w.message)]


def test_knobs_switch_the_outputs(tmp_path) -> None:
    out = TraceWriter(tmp_path, save_images=False, save_tensors=True).write(_trace(), {})
    assert not list(out.glob("*.png"))
    assert set(torch.load(out / TENSORS)) == {
        "batch/input_raw",
        "model/output[generator]",
        "batch/maps",
    }
    out = TraceWriter(tmp_path / "b", save_json=False).write(_trace(), {})
    assert not (out / MANIFEST).exists()


def test_a_line_mask_applied_in_the_image_domain_is_flagged(tmp_path) -> None:
    img = torch.rand(1, 1, 32, 32) + 0.5
    img[..., ::2, :] = 0.0
    trace = st.SnapshotTrace(phase="train", step=0)
    with st.active(trace):
        st.record(
            "prepare",
            "x",
            {"input": fft2c(img.to(torch.complex64))},
            views={"input": View(kspace=True, authoritative=True)},
        )
    out = TraceWriter(tmp_path).write(trace, {})
    note = json.loads((out / MANIFEST).read_text())["stages"][0]["tensors"][0]["note"]
    assert "DOMAIN SUPERPOSITION" in note


def test_a_tensor_that_contradicts_the_declared_log_state_is_noted_not_drawn(tmp_path) -> None:
    """The declaration wins: no PNG for that tensor, a manifest note, the rest still rendered."""
    k = fft2c(_image().to(torch.complex64)) * 1000.0  # |k|max far above any log1p output
    trace = st.SnapshotTrace(phase="train", step=0)
    with st.active(trace):
        st.record(
            "model",
            "out",
            {"model_output": k, "image": _image()},
            views={"model_output": View(kspace=True, authoritative=True, log_scaled=True)},
        )
    out = TraceWriter(tmp_path).write(trace, {})
    bad, good = json.loads((out / MANIFEST).read_text())["stages"][0]["tensors"]
    assert bad["png"] == [] and "LOG STATE in model_output" in bad["note"]
    assert "compressed-domain ceiling" in bad["note"]
    assert len(good["png"]) == 1


def test_a_preview_png_decodes_to_the_save_image_pixels(tmp_path) -> None:
    import numpy as np
    from torchvision.utils import save_image

    from spectramr.infrastructure.training.snapshot.render import render_image_preview

    out = TraceWriter(tmp_path).write(_trace(), {})
    entry = json.loads((out / MANIFEST).read_text())["stages"][1]["tensors"][0]
    save_image(render_image_preview(_image(), in_kspace=False)[:1], str(tmp_path / "ref.png"))
    with open_png(tmp_path / entry["png"][0]) as new, open_png(tmp_path / "ref.png") as ref:
        assert new.mode == ref.mode
        np.testing.assert_array_equal(np.asarray(new), np.asarray(ref))


def _same(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    return type(b) is dict and list(a) == list(b) and all(_same(a[k], b[k]) for k in a)


@pytest.mark.differential
def test_tensors_pt_reads_back_as_torch_save_wrote_it(tmp_path) -> None:
    trace = _trace()
    out = TraceWriter(tmp_path, save_images=False, save_tensors=True).write(trace, {})
    torch.save({f"{s.group}/{s.name}": s.tensors for s in trace.stages}, tmp_path / "old.pt")
    got = torch.load(out / TENSORS, weights_only=True)
    assert _same(got, torch.load(tmp_path / "old.pt", weights_only=True))
