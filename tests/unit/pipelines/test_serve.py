"""``spectramr serve``: a loopback MRD session through the zero-filled and the checkpoint routes."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

mrd = pytest.importorskip("spectramr_io.mrd_stream")

from spectramr.data.scan_import.settings import (  # noqa: E402
    settled_oversampling,
    settled_readout_axis,
)
from spectramr.pipelines import serve  # noqa: E402

# (phase, readout) of the recon matrix.
H, W, SLICES, COILS = 40, 32, 2, 4
CPU = torch.device("cpu")


def _header(ny: int, nx: int, encoded_nx: int) -> str:
    space = "".join(
        f"<{name}><matrixSize><x>{x}</x><y>{ny}</y><z>1</z></matrixSize>"
        f"<fieldOfView_mm><x>240</x><y>192</y><z>5</z></fieldOfView_mm></{name}>"
        for name, x in (("encodedSpace", encoded_nx), ("reconSpace", nx))
    )
    return (
        f"<ismrmrdHeader><encoding>{space}<encodingLimits><kspace_encoding_step_1>"
        f"<center>{ny // 2}</center></kspace_encoding_step_1></encodingLimits>"
        "<trajectory>cartesian</trajectory></encoding></ismrmrdHeader>"
    )


def _kspace(ny: int = H, nx: int = W, oversampling: int = 1) -> np.ndarray:
    """(slice, coil, ky, kx): off-centre blocks, so a swapped or flipped axis shows."""
    image = np.zeros((SLICES, COILS, ny, nx), np.complex64)
    for s in range(SLICES):
        image[s, :, 4 + s : 12, 6:20] = (1 + s) * np.arange(1, COILS + 1)[:, None, None]
    pad = (oversampling - 1) * nx // 2
    image = np.pad(image, ((0, 0), (0, 0), (0, 0), (pad, pad)))
    k = np.fft.fft2(np.fft.ifftshift(image, axes=(-2, -1)), norm="ortho")
    return np.fft.fftshift(k, axes=(-2, -1)).astype(np.complex64)


def _rss(k: np.ndarray) -> np.ndarray:
    x = np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm="ortho")
    return np.sqrt((np.abs(np.fft.fftshift(x, axes=(-2, -1))) ** 2).sum(-3))


def _session(reconstruct, k: np.ndarray, recon_nx: int | None = None) -> list:
    acquisitions = [
        mrd.acquisition(k[s, :, j], kspace_encode_step_1=j, slice=s)
        for s in range(k.shape[0])
        for j in range(k.shape[2])
    ]
    handle = serve.handler(reconstruct, "test <arm>")
    with mrd.MrdServer(handle, port=0) as server:
        thread = threading.Thread(target=server.serve_one, daemon=True)
        thread.start()
        out = list(
            mrd.stream(
                acquisitions,
                port=server.address[1],
                header=_header(k.shape[2], recon_nx or k.shape[3], k.shape[3]),
            )
        )
        thread.join(60)
    return out


def _check(images: list, k: np.ndarray, rtol: float, crop: slice = slice(None)) -> None:
    assert [type(i).__name__ for i in images] == ["Image"] * SLICES
    for s, image in enumerate(images):
        assert int(image.head["slice"]) == s
        assert "not for clinical use" in image.attributes and "&lt;arm&gt;" in image.attributes
        want = _rss(k[s])[:, crop]
        np.testing.assert_allclose(image.data[0, 0], want, rtol=rtol, atol=rtol * want.max())


@pytest.fixture(autouse=True)
def opened(monkeypatch) -> list:
    """What ``checkpoint`` opened; no file stands behind these checkpoints."""
    seen: list = []
    monkeypatch.setattr(serve, "open_model", lambda *a, **_: seen.append(a) or "the model")
    return seen


def test_zero_filled_session() -> None:
    k = _kspace()
    _check(_session(serve.zero_filled(CPU), k), k, 1e-5)


def _served_arm(tmp_path, phase_axis: int, declared: bool = True):
    """The director tests' arm, its k-space (32, 40), with ``phase_axis`` declared or left out."""
    from tests.unit.pipelines.test_infer_director import _arm_with

    config, _ = _arm_with(tmp_path, {})
    modes = config.data.modes
    output = modes.infer.output.model_copy(update={"format": "h5"})
    infer_mode = modes.infer.model_copy(update={"output": output})
    acquisition = config.data.acquisition.model_copy(update={"phase_encode_axis": phase_axis})
    data = config.data.model_copy(
        update={
            "acquisition": acquisition if declared else None,
            "modes": modes.model_copy(update={"infer": infer_mode}),
            # One live acquisition has no other repetition.
            "use_repetitions": False,
            "nex_fallback": "all_reps",
            "emit_alternate_input": False,
        }
    )
    return config.model_copy(update={"data": data})


@pytest.mark.parametrize(
    ("phase_axis", "oversampling", "choice"),
    [(-1, 1, None), (-1, 2, "remove"), (-2, 2, "remove"), (-1, 1, "keep")],
)
def test_checkpoint_session_runs_the_infer_loader(
    tmp_path, monkeypatch, phase_axis, oversampling, choice
) -> None:
    """The session file is served by the arm's own loader; only the model is replaced."""
    from spectramr.infrastructure.physics.fft_ops import ifft2c
    from spectramr.pipelines.infer_director import run_infer_through_director

    config = _served_arm(tmp_path, phase_axis)
    # The file must be (32, 40): (readout, phase) for axis -1, (phase, readout) for -2.
    ny, nx = (40, 32) if phase_axis == -1 else (32, 40)
    seen: list[str] = []

    def stand_in(x, batch):  # (slices, re/im interleaved coils, H, W) k-space -> one image
        assert x.shape[-2:] == (32, 40), "the model saw oversampled or transposed k-space"
        k = torch.complex(x[:, 0::2], x[:, 1::2])
        return ifft2c(k).abs().pow(2).sum(1, keepdim=True).sqrt()

    def without_a_model(*, settings, input_path, output_path, device, **_):
        seen.append(input_path.name)
        return run_infer_through_director(
            settings,
            [input_path],
            predict=stand_in,
            output_dir=output_path,
            device=torch.device(device),
        )

    monkeypatch.setattr(serve, "run_inference_pipeline", without_a_model)
    reconstruct = serve.checkpoint(
        config,
        tmp_path / "best.pt",
        CPU,
        axis=settled_readout_axis(config, None, "--readout-axis"),
        oversampling=choice,
        work_dir=tmp_path,
    )
    sent = _kspace(ny, nx, oversampling)
    if choice == "keep":  # the arm sees the encoded readout; only the image is cropped
        recon_nx = nx // 2
        images = _session(reconstruct, sent, recon_nx=recon_nx)
        _check(images, sent, 1e-4, crop=slice(nx // 4, nx // 4 + recon_nx))
    else:
        _check(_session(reconstruct, sent, recon_nx=nx), _kspace(ny, nx), 1e-4)
    assert seen == ["9000000000_T101.h5"]
    assert not list(tmp_path.glob("serve-*"))


def test_each_volume_is_inferred_once_and_its_images_keep_their_place(
    tmp_path, monkeypatch, opened
) -> None:
    """Grids arrive sorted by slice first, so the slices of two repetitions interleave. Both
    volumes run on the one model opened before the first grid came."""
    grids = [SimpleNamespace(counters=(s, 0, 0, r, 0, 0)) for s in range(3) for r in range(2)]
    volumes: list[list[tuple[int, ...]]] = []

    def write(tmp, name, members, axis, oversampling):
        volumes.append([g.counters for g in members])
        return tmp / "in.h5"

    def read(path, count, axis):
        return np.stack([np.full((2, 2), 10 * c[3] + c[0]) for c in volumes[-1]])

    monkeypatch.setattr(serve, "write_session_input", write)
    monkeypatch.setattr(serve, "read_session_volume", read)
    used: list = []

    def infer(*, loaded, **_):
        used.append(loaded)
        return {"outputs": ["out.h5"]}

    monkeypatch.setattr(serve, "run_inference_pipeline", infer)
    arm = _served_arm(tmp_path, -1)
    reconstruct = serve.checkpoint(arm, tmp_path / "b.pt", CPU, axis="first")
    assert opened == [(arm, tmp_path / "b.pt", CPU)]
    images = reconstruct(grids)
    assert used == ["the model"] * 2 and len(opened) == 1
    assert volumes == [[(s, 0, 0, r, 0, 0) for s in range(3)] for r in range(2)]
    assert [int(i[0, 0]) for i in images] == [0, 10, 1, 11, 2, 12]


def test_a_folder_that_cannot_be_removed_does_not_hide_the_error(
    tmp_path, monkeypatch, caplog
) -> None:
    monkeypatch.setattr(serve.shutil, "rmtree", lambda *a, **k: None)
    with pytest.raises(ValueError, match="the reason"), serve._scan_folder(tmp_path):
        raise ValueError("the reason")
    (left,) = tmp_path.glob("serve-*")
    assert str(left) in caplog.text


def test_an_unsettled_or_contradicted_readout_axis_is_refused(tmp_path) -> None:
    silent = _served_arm(tmp_path, -1, declared=False)
    with pytest.raises(ValueError, match="give --readout-axis"):
        settled_readout_axis(silent, None, "--readout-axis")
    assert settled_readout_axis(silent, "last", "--readout-axis") == "last"
    with pytest.raises(ValueError, match="contradicts"):
        settled_readout_axis(_served_arm(tmp_path / "two", -1), "last", "--readout-axis")


def test_an_oversampled_scan_is_refused_until_the_choice_is_made(tmp_path, caplog) -> None:
    reconstruct = serve.checkpoint(_served_arm(tmp_path, -1), tmp_path / "b.pt", CPU, axis="first")
    with pytest.raises(mrd.RemoteError, match="ReadoutOversamplingUnsettledError"):
        _session(reconstruct, _kspace(40, 32, 2), recon_nx=32)
    assert "'remove' for an arm" in caplog.text and "'keep' for an arm" in caplog.text


def test_an_arm_that_crops_raw_kspace_itself_is_served_the_scan_as_acquired(tmp_path) -> None:
    arm = _served_arm(tmp_path, -1)
    processing = arm.data.processing.model_copy(update={"image_domain_crop_or_pad": (32, 40)})
    arm = arm.model_copy(update={"data": arm.data.model_copy(update={"processing": processing})})
    assert settled_oversampling(arm, None, "--readout-oversampling") == "keep"
    with pytest.raises(ValueError, match="contradicts"):
        settled_oversampling(arm, "remove", "--readout-oversampling")


def test_an_arm_without_a_readable_output_is_refused(tmp_path) -> None:
    from tests.unit.pipelines.test_infer_director import _arm_with

    config, _ = _arm_with(tmp_path, {})  # declares nifti
    with pytest.raises(ValueError, match="h5 or npy"):
        serve.checkpoint(config, tmp_path / "best.pt", CPU, axis="first")


def test_a_session_is_kept_only_when_asked(tmp_path) -> None:
    from spectramr.data.incoming_sessions import IncomingSessions
    from spectramr.data.session_file import SessionFile

    k = _kspace()
    sent = [
        mrd.acquisition(k[s, :, j], kspace_encode_step_1=j, slice=s)
        for s in range(SLICES)
        for j in range(H)
    ]
    for keep in (None, IncomingSessions(tmp_path / "kept", "T1", "last", None)):
        assert not (tmp_path / "kept").exists()
        handle = serve.handler(serve.zero_filled(CPU), "test", keep)
        with mrd.MrdServer(handle, port=0) as server:
            thread = threading.Thread(target=server.serve_one, daemon=True)
            thread.start()
            out = list(mrd.stream(sent, port=server.address[1], header=_header(H, W, W)))
            thread.join(60)
        assert len(out) == SLICES
    (path,) = (tmp_path / "kept").iterdir()
    file = SessionFile(path)
    assert file.slices == SLICES and file.stated["T1"] == {
        "voxel_mm": (4.8, 7.5, 5.0), "phase_encode_axis": -2,
    }  # fmt: skip
    np.testing.assert_allclose(file.plane("contrasts/T1/kspace", 1).numpy(), k[1], atol=1e-5)


def test_a_failed_reconstruction_loses_no_scan_and_a_failed_save_no_image() -> None:
    from types import SimpleNamespace

    sent = [mrd.acquisition(_kspace()[0, :, j], kspace_encode_step_1=j) for j in range(H)]
    header = SimpleNamespace(xml=_header(H, W, W))
    saved = []

    def broken(grids):
        raise RuntimeError("no memory")

    keep = SimpleNamespace(save=lambda xml, grids: saved.append(len(grids)))
    with pytest.raises(RuntimeError, match="no memory"):
        list(serve.handler(broken, "test", keep)(None, header, sent))
    assert saved == [1]

    def full(xml, grids):
        raise OSError("disk full")

    images = serve.handler(serve.zero_filled(CPU), "test", SimpleNamespace(save=full))
    out = images(None, header, sent)
    next(out)
    with pytest.raises(OSError, match="disk full"):
        next(out)
