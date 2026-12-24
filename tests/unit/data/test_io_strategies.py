"""Unit tests for IO strategies for MRI data loading.

Tests cover:
- BaseIOStrategy abstract class
- FastMRIH5Strategy for H5 files
- NiftiStrategy for NIfTI files
- DicomStrategy for DICOM files
- Format-agnostic data loading
- Error handling
- Sensitivity map loading
"""

from __future__ import annotations

import struct
from unittest.mock import patch

import numpy as np
import pytest
import torch

from spectramr.data.io_strategies import (
    AutoDetectStrategy,
    BartCflStrategy,
    BaseIOStrategy,
    DicomStrategy,
    FastMRIH5Strategy,
    IOStrategyFactory,
    IsmrmrdStrategy,
    MatStrategy,
    NiftiStrategy,
    TwixStrategy,
    load_tensor_from_file,
)
from tests.utils.nibabel_oracle import nib


class TestBaseIOStrategy:
    """Test BaseIOStrategy abstract class."""

    def test_cannot_instantiate_abstract_class(self) -> None:
        """Test that BaseIOStrategy cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseIOStrategy()  # type: ignore

    def test_load_method_required(self) -> None:
        """Test that load method is abstract."""

        class IncompleteStrategy(BaseIOStrategy):
            pass

        with pytest.raises(TypeError):
            IncompleteStrategy()  # type: ignore

    def test_load_sensitivity_default_pt(self, tmp_path) -> None:
        """Test loading sensitivity map from .pt file."""

        class ConcreteStrategy(BaseIOStrategy):
            def load(self, path, metadata=None):
                return {"data": torch.tensor([1, 2, 3])}

        strategy = ConcreteStrategy()

        torch.save(torch.tensor([1, 2, 3]), tmp_path / "sens.pt")
        result = strategy.load_sensitivity(str(tmp_path / "sens.pt"))
        assert result is not None

    def test_load_sensitivity_default_npy(self, tmp_path) -> None:
        """Test loading sensitivity map from .npy file."""

        class ConcreteStrategy(BaseIOStrategy):
            def load(self, path, metadata=None):
                return {"data": torch.tensor([1, 2, 3])}

        strategy = ConcreteStrategy()

        np.save(tmp_path / "sens.npy", np.array([1, 2, 3]))
        result = strategy.load_sensitivity(str(tmp_path / "sens.npy"))
        assert result is not None

    def test_load_sensitivity_unsupported_format(self) -> None:
        """Test that unsupported format raises ValueError."""

        class ConcreteStrategy(BaseIOStrategy):
            def load(self, path, metadata=None):
                return {"data": torch.tensor([1, 2, 3])}

        strategy = ConcreteStrategy()

        with pytest.raises(ValueError):
            strategy.load_sensitivity("/path/to/sens.txt")

    def test_load_sensitivity_npy_float64_downcast_to_float32(self, tmp_path) -> None:
        """dtype guard (2026-07-02): a double-stored real ``.npy`` must load as
        float32, not silently upcast the (float32) model downstream."""

        class ConcreteStrategy(BaseIOStrategy):
            def load(self, path, metadata=None):
                return {"data": torch.tensor([1.0])}

        strategy = ConcreteStrategy()
        np.save(tmp_path / "sens.npy", np.ones((2, 4), dtype=np.float64))
        result = strategy.load_sensitivity(str(tmp_path / "sens.npy"))
        assert result.dtype == torch.float32

    def test_load_sensitivity_npy_complex_preserved(self, tmp_path) -> None:
        """Complex sensitivity maps must NOT be coerced to real by the guard."""

        class ConcreteStrategy(BaseIOStrategy):
            def load(self, path, metadata=None):
                return {"data": torch.tensor([1.0])}

        strategy = ConcreteStrategy()
        np.save(tmp_path / "sens.npy", np.ones((2, 4), dtype=np.complex128))
        result = strategy.load_sensitivity(str(tmp_path / "sens.npy"))
        assert torch.is_complex(result)


class TestFastMRIH5Strategy:
    """Test FastMRIH5Strategy for H5 file loading."""

    def test_fastmri_h5_strategy_rejects_nifti_path(self) -> None:
        """IOM-003: a NIfTI path into FastMRIH5Strategy must RAISE, not silently
        delegate to NiftiStrategy (NN#3 / pitfall #9 — no silent fallbacks)."""
        strategy = FastMRIH5Strategy()
        with pytest.raises(ValueError, match="NIfTI path"):
            strategy.load("/tmp/sub-01_T1w.nii.gz")
        with pytest.raises(ValueError, match="NIfTI path"):
            strategy.load("/tmp/sub-01_T1w.nii")


class TestNiftiStrategy:
    """Test NiftiStrategy for NIfTI file loading."""

    # Real files: the strategy reads through spectramr.data.readers, so a mocked
    # nibabel.load no longer stands in for the file.
    @staticmethod
    def _save(tmp_path, data: np.ndarray, affine: np.ndarray | None = None) -> str:
        from tests.utils import nifti_fixture as nii
        path = str(tmp_path / "file.nii.gz")
        nii.save(nii.Nifti1Image(data, np.eye(4) if affine is None else affine), path)
        return path

    def test_load_3d_nifti(self, tmp_path) -> None:
        """Test loading 3D NIfTI file."""
        path = self._save(tmp_path, np.random.randn(16, 12, 8).astype(np.float32))

        result = NiftiStrategy().load(path)

        assert result["data"] is not None
        assert result["data"].ndim == 4  # Should add channel dimension

    def test_load_4d_nifti(self, tmp_path) -> None:
        """Test loading 4D NIfTI file."""
        path = self._save(tmp_path, np.random.randn(16, 12, 8, 3).astype(np.float32))

        result = NiftiStrategy().load(path)

        assert result["data"].shape[0] == 3  # Channels

    def test_4d_slice_index_selects_depth_of_every_channel(self, tmp_path) -> None:
        """On a (X, Y, Z, C) file ``slice_index`` is depth (axis 2), not the channel axis."""
        vol = np.random.default_rng(1).standard_normal((6, 5, 7, 3)).astype(np.float32)
        path = self._save(tmp_path, vol)
        full = NiftiStrategy().load(path)["data"]  # (C, X, Y, Z)
        for z in range(7):
            got = NiftiStrategy().load(path, {"slice_index": z})["data"]
            assert got.shape == (3, 6, 5, 1)
            assert torch.equal(got[..., 0], full[..., z])

    def test_a_sliced_dicom_series_keeps_its_readers_refusal(self, tmp_path) -> None:
        """Only a NIfTI's header is peeked for its rank; a series directory routed here is not."""
        folder = tmp_path / "series"
        from spectramr_io.testing import dicom

        dicom.stack(folder)
        with pytest.raises(ValueError, match="no Ellipsis"):
            NiftiStrategy().load(str(folder), {"slice_index": 1})

    def test_3d_slice_index_is_unchanged(self, tmp_path) -> None:
        vol = np.random.default_rng(0).standard_normal((6, 5, 7)).astype(np.float32)
        path = self._save(tmp_path, vol)
        got = NiftiStrategy().load(path, {"slice_index": 2})["data"]
        assert got.shape == (1, 6, 5, 1)
        assert np.array_equal(got[0, :, :, 0].numpy(), vol[..., 2])

    def test_load_nifti_preserves_affine(self, tmp_path) -> None:
        """Test that affine matrix is preserved."""
        custom_affine = np.array(
            [
                [2, 0, 0, 0],
                [0, 2, 0, 0],
                [0, 0, 2, 0],
                [0, 0, 0, 1],
            ]
        )
        path = self._save(tmp_path, np.random.randn(8, 8, 4).astype(np.float32), custom_affine)

        result = NiftiStrategy().load(path)

        assert np.allclose(result["affine"], custom_affine)


class TestDicomStrategy:
    """Test DicomStrategy for DICOM loading."""

    def test_autodetect_routes_ima_to_dicom(self) -> None:
        """Siemens ``.IMA`` (uppercase DICOM export) routes to DicomStrategy.

        The strategy table advertises DicomStrategy for ``.dcm``/``.IMA``, but the
        AutoDetect factory matched only ``.dcm``/``.dicom`` — a ``.IMA`` path silently
        fell through to the NIfTI default (pitfall #16: advertised but unwired). Patch
        DicomStrategy.load so no real DICOM is needed; the routing is what's asserted.
        """
        sentinel = {"reader": "dicom-routed"}
        with patch.object(DicomStrategy, "load", return_value=sentinel) as routed:
            out = AutoDetectStrategy().load("/data/STJUDE_Siemens_SKYRA_3T_08132015.IMA")
        routed.assert_called_once()
        assert out is sentinel


class TestIOStrategyFactory:
    """Test IO strategy factory or selection."""

    def test_fastmri_strategy_selection(self) -> None:
        """Test selecting FastMRI strategy."""
        # The factory pattern varies by implementation
        # This assumes IOStrategyFactory.get() or similar
        try:
            from spectramr.data.io_strategies import IOStrategyFactory

            strategy = IOStrategyFactory.get("fastmri_h5")
            assert isinstance(strategy, FastMRIH5Strategy)
        except ImportError:
            # Factory may not be implemented
            pass


class TestIOStrategyIntegration:
    """Integration tests for IO strategies."""

    @pytest.mark.differential
    def test_error_handling_missing_file(self) -> None:
        """Test error handling for missing file."""
        strategy = NiftiStrategy()

        with (
            patch.object(nib.module(), "load", side_effect=FileNotFoundError),
            pytest.raises(FileNotFoundError),
        ):
            strategy.load("/path/to/nonexistent.nii.gz")

    @pytest.mark.differential
    def test_error_handling_corrupted_file(self) -> None:
        """Test error handling for corrupted file."""
        strategy = FastMRIH5Strategy()

        with patch("h5py.File", side_effect=OSError("Corrupted file")):
            with pytest.raises(OSError):
                strategy.load("/path/to/corrupted.h5")

    def test_autodetect_unknown_extension_raises_not_nifti(self) -> None:
        """An unrecognised extension must raise, not silently default to NIfTI.

        Regression for the warn-and-degrade fallback (pitfalls #9/#10): an
        extensionless DICOM or a typo'd path was handed to nibabel instead of
        failing loud.
        """
        with pytest.raises(ValueError, match=r"(?i)unrecognised|unknown"):
            AutoDetectStrategy().load("/data/scan.weirdext")


def _write_bart(directory, name: str, arr: np.ndarray):
    """Write a synthetic BART ``.cfl``/``.hdr`` pair (column-major complex64).

    Mirrors BART's on-disk convention: the ``.hdr`` carries a ``# Dimensions``
    comment followed by the space-separated dim vector; the ``.cfl`` is raw
    little-endian complex64 stored in Fortran (column-major) order. Returns the
    ``.cfl`` path.
    """
    dims = list(arr.shape)
    (directory / f"{name}.hdr").write_text("# Dimensions\n" + " ".join(str(d) for d in dims) + "\n")
    arr.astype(np.complex64).flatten(order="F").tofile(directory / f"{name}.cfl")
    return directory / f"{name}.cfl"


class TestBartCflStrategy:
    """BART ``.cfl``/``.hdr`` reader (E2 — non-Cartesian k-space)."""

    def test_reads_complex_array_with_bart_dims(self, tmp_path) -> None:
        """A ``.cfl``/``.hdr`` pair round-trips to a complex tensor + dim vector."""
        rng = np.random.default_rng(0)
        arr = (rng.standard_normal((2, 3, 1, 2)) + 1j * rng.standard_normal((2, 3, 1, 2))).astype(
            np.complex64
        )
        cfl = _write_bart(tmp_path, "k", arr)

        out = BartCflStrategy().load(str(cfl))

        assert out["header"]["bart_dims"] == [2, 3, 1, 2]
        data = out["data"]
        assert torch.is_complex(data)
        assert tuple(data.shape) == (2, 3, 1, 2)
        np.testing.assert_allclose(data.numpy(), arr, rtol=1e-5, atol=1e-5)

    def test_accepts_basename_without_cfl_suffix(self, tmp_path) -> None:
        """BART addresses arrays by basename; the reader accepts that too."""
        arr = np.ones((2, 2), dtype=np.complex64)
        _write_bart(tmp_path, "vol", arr)

        out = BartCflStrategy().load(str(tmp_path / "vol"))
        assert tuple(out["data"].shape) == (2, 2)

    def test_metadata_stamps_format(self, tmp_path) -> None:
        """Provenance: the resolved format is recorded (pitfall #15)."""
        arr = np.zeros((1, 1), dtype=np.complex64)
        cfl = _write_bart(tmp_path, "z", arr)
        out = BartCflStrategy().load(str(cfl))
        assert out["metadata"]["format"] == "bart_cfl"

    def test_missing_hdr_raises_not_silent(self, tmp_path) -> None:
        """No silent fallback (pitfall #9): a ``.cfl`` without its ``.hdr`` raises."""
        (tmp_path / "k.cfl").write_bytes(b"\x00" * 8)
        with pytest.raises((FileNotFoundError, ValueError)):
            BartCflStrategy().load(str(tmp_path / "k.cfl"))

    def test_element_count_mismatch_raises(self, tmp_path) -> None:
        """Header dims must match the ``.cfl`` byte count, else raise."""
        (tmp_path / "k.hdr").write_text("# Dimensions\n2 3 1 2\n")  # expects 12 complex
        (tmp_path / "k.cfl").write_bytes(b"\x00" * 8)  # one complex64 only
        with pytest.raises(ValueError):
            BartCflStrategy().load(str(tmp_path / "k.cfl"))

    def test_factory_resolves_bart(self) -> None:
        """The reader is registered under both ``bart`` and ``bart_cfl``."""
        assert isinstance(IOStrategyFactory.get("bart"), BartCflStrategy)
        assert isinstance(IOStrategyFactory.get("bart_cfl"), BartCflStrategy)

    def test_autodetect_routes_cfl_to_bart(self, tmp_path) -> None:
        """``.cfl`` suffix dispatches to the BART reader, not the NIfTI default."""
        arr = np.ones((2, 2), dtype=np.complex64)
        cfl = _write_bart(tmp_path, "k", arr)
        out = AutoDetectStrategy().load(str(cfl))
        assert torch.is_complex(out["data"])
        assert out["header"]["bart_dims"] == [2, 2]


class TestIsmrmrdStrategy:
    """ISMRMRD ``.mrd`` raw-acquisition reader (spec E1)."""

    @pytest.mark.differential
    def test_metadata_stamps_format(self, tmp_path) -> None:
        p = tmp_path / "scan.mrd"
        _write_mrd(p)
        out = IsmrmrdStrategy().load(str(p))
        assert out["metadata"]["format"] == "ismrmrd"

    def test_missing_file_raises(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            IsmrmrdStrategy().load(str(tmp_path / "nope.mrd"))

    def test_native_load_keeps_imaging_rows_and_the_include_categories(
        self, tmp_path
    ) -> None:
        from spectramr_io.testing import ismrmrd
        heads, data, traj = ismrmrd.acquisitions(
            rows=[((), 2, 2), ((ismrmrd.CAL,), 2, 2), ((ismrmrd.NOISE,), 2, 2)]
        )
        p = ismrmrd.write(tmp_path / "scan.mrd", heads, data, traj)
        imaging = IsmrmrdStrategy().load(str(p))
        assert tuple(imaging["kspace"].shape) == (1, 3, 20)
        assert tuple(imaging["trajectory"].shape) == (1, 20, 2)
        kept = IsmrmrdStrategy().load(str(p), include=("calibration", "noise"))
        assert tuple(kept["kspace"].shape) == (3, 3, 20)
        assert kept["header"]["n_acquisitions"] == 3

    @pytest.mark.parametrize("prefix", ["", "ns0:"])
    def test_parse_header_reads_trajectory_and_matrix(self, prefix) -> None:
        decl = "xmlns:ns0" if prefix else "xmlns"
        xml = (
            f'<{prefix}ismrmrdHeader {decl}="http://www.ismrm.org/ISMRMRD"><{prefix}encoding>'
            f"<{prefix}trajectory>radial</{prefix}trajectory><{prefix}encodedSpace>"
            f"<{prefix}matrixSize><{prefix}x>4</{prefix}x><{prefix}y>5</{prefix}y>"
            f"<{prefix}z>1</{prefix}z></{prefix}matrixSize></{prefix}encodedSpace>"
            f"</{prefix}encoding></{prefix}ismrmrdHeader>"
        )
        got = IsmrmrdStrategy._parse_header(xml.encode())
        assert got == {
            "raw_xml_present": True,
            "trajectory": "radial",
            "encoded_matrix": [4, 5, 1],
            "parsed": True,
        }

    def test_parse_header_keeps_its_tolerance_on_a_malformed_body(self) -> None:
        assert IsmrmrdStrategy._parse_header("<ismrmrdHeader>") == {
            "raw_xml_present": True,
            "parsed": False,
        }
        bad_number = "<ismrmrdHeader><encoding><trajectory>x</trajectory></encoding>"
        bad_number += "<sequenceParameters><TR>fast</TR></sequenceParameters></ismrmrdHeader>"
        assert IsmrmrdStrategy._parse_header(bad_number)["parsed"] is False

    @pytest.mark.differential
    def test_non_ismrmrd_hdf5_raises(self, tmp_path) -> None:
        from tests.utils.h5py_oracle import h5py

        p = tmp_path / "bad.h5"
        with h5py.File(p, "w") as f:
            f.create_dataset("foo", data=np.zeros(3))
        with pytest.raises(ValueError, match="No ISMRMRD group"):
            IsmrmrdStrategy().load(str(p))

    @pytest.mark.differential
    def test_factory_and_autodetect(self, tmp_path) -> None:
        assert isinstance(IOStrategyFactory.get("ismrmrd"), IsmrmrdStrategy)
        p = tmp_path / "s.mrd"
        _write_mrd(p)
        out = AutoDetectStrategy().load(str(p))
        assert torch.is_complex(out["kspace"])

    @pytest.mark.differential
    def test_autodetect_routes_ismrmrd_in_h5_to_ismrmrd(self, tmp_path) -> None:
        """An ISMRMRD container saved as .h5 (kasper monitored spiral) must route
        to IsmrmrdStrategy, not FastMRIH5Strategy — sniffed by structure."""
        p = tmp_path / "SPIFI_monitored.h5"
        _write_mrd(p)  # writes the dataset/data + dataset/xml ISMRMRD structure
        assert IsmrmrdStrategy.is_ismrmrd_h5(str(p)) is True
        out = AutoDetectStrategy().load(str(p))
        assert torch.is_complex(out["kspace"])  # the ISMRMRD path fired

    @pytest.mark.differential
    def test_plain_fastmri_h5_is_not_sniffed_as_ismrmrd(self, tmp_path) -> None:
        from tests.utils.h5py_oracle import h5py

        p = tmp_path / "fastmri.h5"
        with h5py.File(p, "w") as f:
            f.create_dataset("kspace", data=np.zeros((2, 2, 4, 4), dtype=np.complex64))
        assert IsmrmrdStrategy.is_ismrmrd_h5(str(p)) is False


class TestMatStrategy:
    """MATLAB v7.3 (and v5) ``.mat`` reader (spec — 4D-flow / OCMR)."""

    def test_missing_file_raises(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            MatStrategy().load(str(tmp_path / "nope.mat"))

    def test_factory_resolves_mat(self) -> None:
        assert isinstance(IOStrategyFactory.get("mat"), MatStrategy)

def _write_mrd(path):
    """A small ISMRMRD container written by the native test helpers."""
    from spectramr_io.testing import ismrmrd
    heads, data, traj = ismrmrd.acquisitions()
    return ismrmrd.write(path, heads, data, traj)


def _write_twix_vd(path, *, field=2.89362, coils=4, n_samp=32, n_acq=2) -> np.ndarray:
    """Write a minimal single-measurement VD TWIX ``.dat`` and return its k-space."""
    asc = (
        f'<ParamLong."iMaxNoOfRxChannels">  {{ {coils}  }}\n'
        "### ASCCONV BEGIN object=MrProtDataImpl version=1 ###\n"
        f"sProtConsistencyInfo.flNominalB0\t = \t{field}\n"
        'tSequenceFileName\t = \t"%SiemensSeq%\\trufi"\n'
        f"sKSpace.lBaseResolution\t = \t{n_samp}\n"
        f"sKSpace.lPhaseEncodingLines\t = \t{n_acq}\n"
        "### ASCCONV END ###\n"
    ).encode("latin-1")

    kspace = (
        np.arange(n_acq * coils * n_samp).reshape(n_acq, coils, n_samp)
        + 1j * np.arange(n_acq * coils * n_samp).reshape(n_acq, coils, n_samp)
    ).astype(np.complex64)

    def _scan(data, eval0=0):  # data: [coils, n_samp]
        head = bytearray(192)
        struct.pack_into("<I", head, 0, 192 + data.shape[0] * (32 + data.shape[1] * 8))  # DMA length
        struct.pack_into("<I", head, 40, eval0)  # eval mask
        struct.pack_into("<H", head, 48, data.shape[1])  # samples
        struct.pack_into("<H", head, 50, data.shape[0])  # channels
        parts = [bytes(head)]
        for c in range(data.shape[0]):
            ch = bytearray(32)
            struct.pack_into("<H", ch, 24, c)
            parts.append(bytes(ch) + data[c].astype(np.complex64).tobytes())
        return b"".join(parts)

    scans = b"".join(_scan(kspace[i]) for i in range(n_acq))
    scans += _scan(np.zeros((1, 16), np.complex64), eval0=0x1)  # ACQEND terminator
    hdr_len = 4 + len(asc)
    body = struct.pack("<I", hdr_len) + asc + scans
    offset = 8 + 152
    entry = struct.pack("<IIQQ64s64s", 1, 1, offset, len(body), b"pat", b"prot")
    path.write_bytes(struct.pack("<II", 0, 1) + entry + body)
    return kspace


class TestTwixStrategy:
    """Siemens TWIX ``.dat`` reader — reads through ``spectramr_io``."""

    def test_reads_kspace_as_complex_torch_tensor(self, tmp_path, monkeypatch) -> None:
        p = tmp_path / "meas.dat"
        expected = _write_twix_vd(p, coils=4, n_samp=32, n_acq=2)
        out = TwixStrategy().load(str(p))
        assert torch.is_tensor(out["kspace"]) and torch.is_complex(out["kspace"])
        assert tuple(out["kspace"].shape) == (2, 4, 32)
        np.testing.assert_allclose(out["kspace"].numpy(), expected)
        # the standard IO contract: 'data' mirrors 'kspace' for a raw-k-space reader
        assert out["data"] is out["kspace"] or torch.equal(out["data"], out["kspace"])

    def test_metadata_and_header_stamped(self, tmp_path, monkeypatch) -> None:
        p = tmp_path / "meas.dat"
        _write_twix_vd(p, field=0.55, coils=4)
        out = TwixStrategy().load(str(p))
        assert out["metadata"]["format"] == "twix"
        assert out["header"]["field_strength_t"] == pytest.approx(0.55)
        assert out["header"]["n_coils"] == 4
        assert out["header"]["sequence"] == "trufi"

    def test_factory_resolves_twix(self) -> None:
        assert isinstance(IOStrategyFactory.get("twix"), TwixStrategy)
        assert isinstance(IOStrategyFactory.get("dat"), TwixStrategy)

    def test_autodetect_routes_dat_to_twix(self, tmp_path, monkeypatch) -> None:
        p = tmp_path / "meas.dat"
        _write_twix_vd(p)
        out = AutoDetectStrategy().load(str(p))
        assert out["metadata"]["format"] == "twix"

    def test_missing_file_raises(self, tmp_path) -> None:
        with pytest.raises((FileNotFoundError, OSError)):
            TwixStrategy().load(str(tmp_path / "nope.dat"))


class TestLoadTensorFromFileDtype:
    """dtype guard for the module-level ``load_tensor_from_file`` (2026-07-02)."""

    def test_npy_real_float64_downcast(self, tmp_path) -> None:
        from spectramr.data.io_strategies import load_tensor_from_file

        p = tmp_path / "x.npy"
        np.save(p, np.ones((3, 3), dtype=np.float64))
        t = load_tensor_from_file(str(p))
        assert t.dtype == torch.float32

    def test_npy_complex_preserved(self, tmp_path) -> None:
        from spectramr.data.io_strategies import load_tensor_from_file

        p = tmp_path / "xc.npy"
        np.save(p, np.ones((3, 3), dtype=np.complex128))
        t = load_tensor_from_file(str(p))
        assert torch.is_complex(t)

    def test_npy_float32_unchanged(self, tmp_path) -> None:
        from spectramr.data.io_strategies import load_tensor_from_file

        p = tmp_path / "x32.npy"
        np.save(p, np.ones((3, 3), dtype=np.float32))
        t = load_tensor_from_file(str(p))
        assert t.dtype == torch.float32


class TestFloat64DowncastWS6:
    """WS6: extend the real-float64→float32 guard beyond ``.npy`` to the ``.pt``
    and HDF5 read paths (load_tensor_from_file, load_sensitivity ``.pt``), which
    previously let a double-stored recon target silently upcast the model.
    Complex stores are still preserved."""

    def test_load_tensor_pt_float64_downcast(self, tmp_path):
        p = tmp_path / "t.pt"
        torch.save(torch.ones(2, 3, dtype=torch.float64), p)
        assert load_tensor_from_file(p).dtype == torch.float32

    @pytest.mark.differential
    def test_load_tensor_h5_float64_downcast(self, tmp_path):
        from tests.utils.h5py_oracle import h5py

        p = tmp_path / "t.h5"
        with h5py.File(p, "w") as f:
            f.create_dataset("data", data=np.ones((2, 3), dtype=np.float64))
        assert load_tensor_from_file(p, h5_keys=("data",)).dtype == torch.float32

    def test_load_tensor_npy_complex_preserved(self, tmp_path):
        p = tmp_path / "t.npy"
        np.save(p, np.ones((2, 3), dtype=np.complex128))
        assert torch.is_complex(load_tensor_from_file(p))

    def test_load_tensor_float32_unchanged(self, tmp_path):
        p = tmp_path / "t.pt"
        torch.save(torch.ones(2, 3, dtype=torch.float32), p)
        assert load_tensor_from_file(p).dtype == torch.float32

    def test_load_sensitivity_pt_float64_downcast(self, tmp_path):
        class ConcreteStrategy(BaseIOStrategy):
            def load(self, path, metadata=None):
                return {"data": torch.tensor([1.0])}

        p = tmp_path / "sens.pt"
        torch.save(torch.ones(2, 4, dtype=torch.float64), p)
        assert ConcreteStrategy().load_sensitivity(str(p)).dtype == torch.float32


class TestLoadReferenceVolumeSkipsKspace:
    """``load()`` reads every dataset in the file. A fastMRI brain multicoil volume is
    ~500 MB of k-space wrapping a ~13 MB reconstruction -- reading it to export the
    reference is a ~40x read amplification across the annotated cohort, for bytes that
    are immediately discarded."""

    def _h5(self, tmp_path, *, rss=True, kspace=True, header=True):
        from tests.utils.h5py_oracle import h5py

        p = tmp_path / "file_brain_AXT2_200_2000019.h5"
        with h5py.File(p, "w") as f:
            if rss:
                f.create_dataset(
                    "reconstruction_rss",
                    data=np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4),
                )
            if kspace:
                f.create_dataset("kspace", data=np.ones((2, 2, 3, 4), dtype=np.complex64))
            if header:
                f.create_dataset("ismrmrd_header", data=np.bytes_(b"<ismrmrdHeader/>"))
        return p

    @pytest.mark.differential
    def test_it_returns_the_reference_and_the_header(self, tmp_path) -> None:
        out = FastMRIH5Strategy.load_reference_volume(self._h5(tmp_path))
        assert tuple(out["data"].shape) == (2, 3, 4)
        assert out["data"].dtype is torch.float32
        assert b"ismrmrdHeader" in bytes(out["header"])

    @pytest.mark.differential
    def test_it_does_not_read_kspace(self, tmp_path) -> None:
        """The point of the method: the k-space is never touched, so it is not in the
        result at all."""
        out = FastMRIH5Strategy.load_reference_volume(self._h5(tmp_path))
        assert "kspace" not in out

    @pytest.mark.differential
    def test_it_works_on_a_file_with_no_kspace(self, tmp_path) -> None:
        out = FastMRIH5Strategy.load_reference_volume(self._h5(tmp_path, kspace=False))
        assert tuple(out["data"].shape) == (2, 3, 4)

    @pytest.mark.differential
    def test_a_file_with_no_reference_raises(self, tmp_path) -> None:
        """No reconstruction_rss means nothing to segment AND nothing to grade against --
        a silent skip would shrink the cohort without saying so."""
        with pytest.raises(KeyError, match="no clean reference"):
            FastMRIH5Strategy.load_reference_volume(self._h5(tmp_path, rss=False))

    @pytest.mark.differential
    def test_the_reference_keeps_slices_on_axis_zero(self, tmp_path) -> None:
        """reconstruction_rss is [S, H, W] on disk and load({"slice_index": i}) indexes
        axis 0. spectramr.data.nifti_export writes its NIfTIs on that contract."""
        p = self._h5(tmp_path)
        vol = FastMRIH5Strategy.load_reference_volume(p)["data"]
        one = FastMRIH5Strategy().load(str(p), {"slice_index": 1})["data"]
        assert torch.equal(vol[1], one)


class TestReadH5Kspace:
    """The h5py ``read_h5_kspace`` oracle the native k-space read must agree with (#1757):
    ``FastMRIH5Strategy.load`` and the M4Raw loader."""

    @staticmethod
    def _file(tmp_path, arr):
        from tests.utils.h5py_oracle import h5py

        p = tmp_path / "k.h5"
        with h5py.File(str(p), "w") as f:
            f.create_dataset("kspace", data=arr)
        return p

    @staticmethod
    def _arr():
        rng = np.random.default_rng(0)
        return (rng.standard_normal((4, 2, 8, 8)) + 1j * rng.standard_normal((4, 2, 8, 8))).astype(
            np.complex64
        )

    @pytest.mark.differential
    def test_whole_read_is_the_array(self, tmp_path) -> None:
        from tests.utils.h5_kspace_oracle import read_h5_kspace
        from tests.utils.h5py_oracle import h5py

        arr = self._arr()
        with h5py.File(str(self._file(tmp_path, arr)), "r") as f:
            assert np.array_equal(read_h5_kspace(f["kspace"]), arr)

    @pytest.mark.differential
    def test_slice_read_is_that_slice_with_the_axis_dropped(self, tmp_path) -> None:
        from tests.utils.h5_kspace_oracle import read_h5_kspace
        from tests.utils.h5py_oracle import h5py

        arr = self._arr()
        with h5py.File(str(self._file(tmp_path, arr)), "r") as f:
            out = read_h5_kspace(f["kspace"], 2)
        assert out.shape == (2, 8, 8)
        assert np.array_equal(out, arr[2])

    @pytest.mark.differential
    def test_out_of_range_raises_naming_the_count(self, tmp_path) -> None:
        """Planted violation: h5py's own error names no slice count."""
        from tests.utils.h5_kspace_oracle import read_h5_kspace
        from tests.utils.h5py_oracle import h5py

        with (
            h5py.File(str(self._file(tmp_path, self._arr())), "r") as f,
            pytest.raises(IndexError, match=r"slice_index=4.*4 slice"),
        ):
            read_h5_kspace(f["kspace"], 4)

    @pytest.mark.differential
    def test_negative_index_is_refused(self, tmp_path) -> None:
        """A negative index would wrap to the last slice and read as success."""
        from tests.utils.h5_kspace_oracle import read_h5_kspace
        from tests.utils.h5py_oracle import h5py

        with (
            h5py.File(str(self._file(tmp_path, self._arr())), "r") as f,
            pytest.raises(IndexError, match="slice_index=-1"),
        ):
            read_h5_kspace(f["kspace"], -1)

    @pytest.mark.differential
    def test_non_integer_index_is_refused(self, tmp_path) -> None:
        from tests.utils.h5_kspace_oracle import read_h5_kspace
        from tests.utils.h5py_oracle import h5py

        with (
            h5py.File(str(self._file(tmp_path, self._arr())), "r") as f,
            pytest.raises(TypeError),
        ):
            read_h5_kspace(f["kspace"], 1.5)  # type: ignore[arg-type]

    @pytest.mark.differential
    def test_numpy_integer_index_is_accepted(self, tmp_path) -> None:
        from tests.utils.h5_kspace_oracle import read_h5_kspace
        from tests.utils.h5py_oracle import h5py

        arr = self._arr()
        with h5py.File(str(self._file(tmp_path, arr)), "r") as f:
            assert np.array_equal(read_h5_kspace(f["kspace"], np.int64(1)), arr[1])

    @pytest.mark.differential
    def test_fastmri_strategy_reads_one_slice_of_a_real_file(self, tmp_path) -> None:
        """The slice-aware branch of ``FastMRIH5Strategy.load`` on disk, not a
        mock: the slice, the dropped axis, and the stamped ``slice_index``."""
        arr = self._arr()
        path = self._file(tmp_path, arr)
        whole = FastMRIH5Strategy().load(str(path))
        assert tuple(whole["kspace"].shape) == (4, 2, 8, 8)
        one = FastMRIH5Strategy().load(str(path), metadata={"slice_index": 3})
        assert tuple(one["kspace"].shape) == (2, 8, 8)
        assert np.array_equal(one["kspace"].numpy(), arr[3])
        assert one["metadata"]["slice_index"] == 3

    @pytest.mark.differential
    def test_fastmri_strategy_out_of_range_slice_raises(self, tmp_path) -> None:
        path = self._file(tmp_path, self._arr())
        with pytest.raises(IndexError, match=r"outside \[-4, 4\)"):
            FastMRIH5Strategy().load(str(path), metadata={"slice_index": 7})


class TestLoadH5DatasetIfPresent:
    """A strict named read: the dataset asked for, or ``None``, never another one."""

    @pytest.mark.differential
    def test_returns_the_named_dataset(self, tmp_path) -> None:
        from spectramr.data.io_strategies import load_h5_dataset_if_present
        from tests.utils.h5py_oracle import h5py

        p = tmp_path / "case.h5"
        mask = np.zeros((8, 8), dtype=bool)
        mask[:, ::2] = True
        with h5py.File(p, "w") as f:
            f.create_dataset("kspace", data=np.ones((2, 8, 8), dtype=np.float32))
            f.create_dataset("mask", data=mask)
        out = load_h5_dataset_if_present(p, "mask")
        assert out is not None and out.dtype == torch.bool
        assert torch.equal(out, torch.from_numpy(mask))

    @pytest.mark.differential
    def test_an_absent_key_is_none_even_when_other_keys_exist(self, tmp_path) -> None:
        """The hazard ``load_tensor_from_file(h5_keys=...)`` has: it would return 'kspace'."""
        from spectramr.data.io_strategies import load_h5_dataset_if_present, load_tensor_from_file
        from tests.utils.h5py_oracle import h5py

        p = tmp_path / "case.h5"
        with h5py.File(p, "w") as f:
            f.create_dataset("kspace", data=np.ones((2, 8, 8), dtype=np.float32))
        assert load_h5_dataset_if_present(p, "mask") is None
        # The preference reader falls back to the first key; that is why it is
        # the wrong tool for a sidecar.
        assert load_tensor_from_file(p, h5_keys=("mask",)).shape == (2, 8, 8)

    def test_a_non_hdf5_path_is_none_without_touching_the_file(self, tmp_path) -> None:
        from spectramr.data.io_strategies import load_h5_dataset_if_present

        assert load_h5_dataset_if_present(tmp_path / "does_not_exist.npy", "mask") is None
        assert load_h5_dataset_if_present(tmp_path / "vol.nii.gz", "mask") is None

    @pytest.mark.differential
    def test_float64_is_downcast_like_every_other_reader(self, tmp_path) -> None:
        from spectramr.data.io_strategies import load_h5_dataset_if_present
        from tests.utils.h5py_oracle import h5py

        p = tmp_path / "case.hdf5"
        with h5py.File(p, "w") as f:
            f.create_dataset("mask", data=np.ones((4, 4), dtype=np.float64))
        out = load_h5_dataset_if_present(p, "mask")
        assert out is not None and out.dtype == torch.float32


class TestAmbiguousH5Keys:
    """An H5 file with several datasets and no matching preference must raise.

    The first-key fallback used to return ``kspace`` for an image path that also
    held ``reconstruction_rss`` (alphabetical order), with no error.
    """

    @staticmethod
    def _two_key_file(tmp_path):
        from tests.utils.h5py_oracle import h5py
        p = tmp_path / "two.h5"
        rss = np.full((2, 4), 3.0, dtype=np.float32)
        with h5py.File(p, "w") as f:
            f.create_dataset("kspace", data=np.zeros((2, 4), dtype=np.complex64))
            f.create_dataset("reconstruction_rss", data=rss)
        return p, rss

    @pytest.mark.differential
    def test_ambiguous_h5_raises(self, tmp_path) -> None:
        p, _ = self._two_key_file(tmp_path)
        with pytest.raises(ValueError, match="kspace"):
            load_tensor_from_file(p)

    @pytest.mark.differential
    def test_ambiguous_h5_with_keys_picks_the_preferred_key(self, tmp_path) -> None:
        p, rss = self._two_key_file(tmp_path)
        out = load_tensor_from_file(p, h5_keys=("reconstruction_rss",))
        assert torch.equal(out, torch.from_numpy(rss))

    @pytest.mark.differential
    def test_ambiguous_h5_with_no_matching_key_raises(self, tmp_path) -> None:
        p, _ = self._two_key_file(tmp_path)
        with pytest.raises(ValueError, match="reconstruction_rss"):
            load_tensor_from_file(p, h5_keys=("mask",))

    @pytest.mark.differential
    def test_single_key_h5_still_loads(self, tmp_path) -> None:
        from tests.utils.h5py_oracle import h5py
        p = tmp_path / "one.h5"
        arr = np.arange(6, dtype=np.float32).reshape(2, 3)
        with h5py.File(p, "w") as f:
            f.create_dataset("anything", data=arr)
        assert torch.equal(load_tensor_from_file(p), torch.from_numpy(arr))
        assert torch.equal(load_tensor_from_file(p, h5_keys=("mask",)), torch.from_numpy(arr))

    @pytest.mark.differential
    def test_complex128_kspace_downcast(self, tmp_path) -> None:
        from tests.utils.h5_kspace_oracle import read_h5_kspace
        from tests.utils.h5py_oracle import h5py

        p = tmp_path / "k128.h5"
        ksp = (np.arange(8) + 1j * np.arange(8)).reshape(2, 4).astype(np.complex128)
        with h5py.File(p, "w") as f:
            f.create_dataset("kspace", data=ksp)
            whole = read_h5_kspace(f["kspace"])
            sliced = read_h5_kspace(f["kspace"], 1)
        assert whole.dtype == np.complex64
        assert sliced.dtype == np.complex64
        np.testing.assert_allclose(whole, ksp.astype(np.complex64))
        np.testing.assert_allclose(sliced, ksp[1].astype(np.complex64))


@pytest.mark.differential
def test_load_torchio_tensor_refuses_an_ambiguous_h5(tmp_path) -> None:
    from spectramr.data.io_strategies import FastMRIH5Strategy
    from tests.utils.h5py_oracle import h5py

    path = tmp_path / "ambiguous.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("aaa", data=np.zeros((2, 2), dtype=np.float32))
        f.create_dataset("zzz", data=np.ones((2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="refusing to guess"):
        FastMRIH5Strategy.load_torchio_tensor(path)
    with h5py.File(path, "r+") as f:
        f.create_dataset("kspace", data=np.full((2, 2), 3.0, dtype=np.float32))
    assert float(FastMRIH5Strategy.load_torchio_tensor(path).max()) == 3.0


# --- per-file facts: one resolve per file version, no stale answer ---


@pytest.fixture
def _no_facts():
    from spectramr.data.readers import file_facts

    file_facts.forget_facts()
    yield file_facts
    file_facts.forget_facts()


def _fastmri_file(path, *, target="reconstruction_rss", header="dataset"):
    from tests.utils.h5py_oracle import h5py

    k = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5).astype(np.complex64)
    with h5py.File(path, "w") as f:
        f["kspace"] = k
        if target:
            f[target] = np.abs(k).sum(1)
        if header == "dataset":
            f["ismrmrd_header"] = "<ismrmrdHeader/>"
        elif header == "attrs":
            f.attrs["ismrmrd_header"] = "<ismrmrdHeader/>"
    return k


@pytest.mark.differential
@pytest.mark.parametrize("target", ["reconstruction_rss", "reconstruction_esc", None])
@pytest.mark.parametrize("header", ["dataset", "attrs", None])
def test_fastmri_load_is_the_same_twice(tmp_path, _no_facts, target, header):
    p = tmp_path / "file_brain_000.h5"
    k = _fastmri_file(p, target=target, header=header)
    strategy = FastMRIH5Strategy()
    cold, warm = (strategy.load(str(p), {"slice_index": 1}) for _ in range(2))
    for out in (cold, warm):
        assert np.array_equal(out["kspace"].numpy(), k[1])
        assert (out["data"] is None) == (target is None)
        assert ("header" in out) == (header is not None)


@pytest.mark.differential
def test_fastmri_layout_follows_a_rewrite(tmp_path, _no_facts):
    import os

    p = tmp_path / "file_brain_000.h5"
    _fastmri_file(p, target=None)
    assert FastMRIH5Strategy().load(str(p))["data"] is None
    _fastmri_file(p, target="reconstruction_rss")
    os.utime(p, ns=(2, 2))
    assert FastMRIH5Strategy().load(str(p))["data"] is not None


@pytest.mark.differential
@pytest.mark.parametrize("header", ["dataset", "attrs", None])
def test_fastmri_header_and_metadata_equal_the_h5py_reads(tmp_path, _no_facts, header):
    from tests.utils.h5py_oracle import h5py

    p = tmp_path / "file_brain_000.h5"
    _fastmri_file(p, header=header)
    with h5py.File(p, "a") as f:
        f.attrs["acquisition"] = "AXT2"
        f.attrs["max"] = np.float32(1.5)
        f.attrs["names"] = np.array([b"a", b"bc"])
    with h5py.File(p, "r") as f:
        want_header = (
            f["ismrmrd_header"][()] if "ismrmrd_header" in f else f.attrs.get("ismrmrd_header")
        )
        want_attrs = dict(f.attrs)
    for _ in range(2):  # cold, then from the per-file facts
        out = FastMRIH5Strategy().load(str(p), {"slice_index": 0})
        ref = FastMRIH5Strategy.load_reference_volume(p)
        for got in (out, ref):
            assert got.get("header") == want_header
            meta = {k: v for k, v in got["metadata"].items() if k != "slice_index"}
            assert set(meta) == set(want_attrs)
            for key, value in want_attrs.items():
                assert type(meta[key]) is type(value) and np.array_equal(meta[key], value), key
        out["metadata"]["acquisition"] = "mutated"  # a caller's edit must not reach the facts


def test_an_ambiguous_h5_key_is_resolved_by_the_native_owner(tmp_path, monkeypatch) -> None:
    from spectramr.core import native_extension
    from spectramr.data.io_strategies import load_tensor_from_file
    from tests.unit.data.readers._native_fixtures import CountingExtension
    from tests.utils.h5py_oracle import h5py

    with h5py.File(tmp_path / "two.h5", "w") as f:
        f["kspace"] = np.ones((2, 2), np.float32)
        f["reconstruction_rss"] = np.zeros((2, 2), np.float32)
    spy = CountingExtension(native_extension.spectramr_io)
    monkeypatch.setattr(native_extension, "spectramr_io", spy)
    assert float(load_tensor_from_file(tmp_path / "two.h5", ("kspace",)).sum()) == 4.0
    assert spy.calls.get("resolve_h5_key") == 1
    with pytest.raises(ValueError, match="refusing to guess"):
        load_tensor_from_file(tmp_path / "two.h5")
