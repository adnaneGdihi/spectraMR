"""The TWIX header and k-space reads through ``spectramr_io``, against byte-built synthetic files.

The expectations are those the retired pure-Python decoder satisfied on the same fixtures (a VD
multi-RAID file and a VB header-only file), so a divergence from it is a failure here. On real
scanner files the Python header parser returned every protocol field as None (it read the first
ASCCONV block, not MeasYaps); ``spectramr_io`` reads MeasYaps, so no real-file equality is asserted.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest
import torch

from spectramr.data.io_strategies import TwixStrategy
from spectramr.data.readers import read
from spectramr.data.readers.headers import twix_header

# --- synthetic TWIX byte builders ---------------------------------------------------

_ACQEND = 0x1  # aulEvalInfoMask bit 0 — last scan of a measurement


def _ascconv(
    *,
    field: float = 2.89362,
    seq: str = r"%SiemensSeq%\trufi",
    base: int = 128,
    pe: int = 128,
    contrasts: int = 1,
    tr_us: int = 5000,
    te_us: tuple[int, ...] = (2500,),
    flip: float = 40.0,
    coils: int = 4,
) -> str:
    """Build a minimal but realistic Siemens ASCCONV protocol block (+ XProtocol coil token)."""
    lines = [
        f'<ParamLong."iMaxNoOfRxChannels">  {{ {coils}  }}',
        "### ASCCONV BEGIN object=MrProtDataImpl@MrProtocolData version=41340007 ###",
        f"sProtConsistencyInfo.flNominalB0\t = \t{field}",
        f'tSequenceFileName\t = \t"{seq}"',
        f"sKSpace.lBaseResolution\t = \t{base}",
        f"sKSpace.lPhaseEncodingLines\t = \t{pe}",
        f"lContrasts\t = \t{contrasts}",
        f"alTR[0]\t = \t{tr_us}",
    ]
    for i, te in enumerate(te_us):
        lines.append(f"alTE[{i}]\t = \t{te}")
    lines.append(f"adFlipAngleDegree[0]\t = \t{flip}")
    lines.append("### ASCCONV END ###")
    return "\n".join(lines) + "\n"


def _scan_header(
    n_samp: int,
    n_chan: int,
    *,
    eval0: int = 0,
    lin: int = 0,
    ave: int = 0,
    sli: int = 0,
    eco: int = 0,
    set_: int = 0,
) -> bytes:
    """A 192-byte VD ``sScanHeader`` with the fields the reader uses.

    The ``sLoopCounter`` (14 uint16 from offset 52) carries Lin/Ave/Sli/…/Set; the
    reader surfaces all of them, so the builder can set the phase-cycle (``set_``),
    slice (``sli``), echo (``eco``) and average (``ave``) axes a real acquisition
    spreads across.
    """
    buf = bytearray(192)
    struct.pack_into("<I", buf, 0, 192 + n_chan * (32 + n_samp * 8))  # DMA length
    struct.pack_into("<I", buf, 40, eval0)  # aulEvalInfoMask[0]
    struct.pack_into("<H", buf, 48, n_samp)  # ushSamplesInScan
    struct.pack_into("<H", buf, 50, n_chan)  # ushUsedChannels
    struct.pack_into("<H", buf, 52, lin)  # sLoopCounter.Lin
    struct.pack_into("<H", buf, 54, ave)  # sLoopCounter.Ave (acquisition/average)
    struct.pack_into("<H", buf, 56, sli)  # sLoopCounter.Sli
    struct.pack_into("<H", buf, 60, eco)  # sLoopCounter.Eco
    struct.pack_into("<H", buf, 66, set_)  # sLoopCounter.Set (bSSFP phase-cycle)
    return bytes(buf)


def _channel(ch_id: int, samples: np.ndarray) -> bytes:
    """A 32-byte VD ``sChannelHeader`` + interleaved complex64 samples."""
    buf = bytearray(32)
    struct.pack_into("<H", buf, 24, ch_id)  # ushChannelId
    return bytes(buf) + np.asarray(samples, dtype=np.complex64).tobytes()


def _scan_block(data: np.ndarray, *, eval0: int = 0, lin: int = 0, **loop: int) -> bytes:
    """One full VD scan: header + every channel's header+samples. ``data`` is [n_chan, n_samp].

    Extra ``loop`` kwargs (``ave``/``sli``/``eco``/``set_``) set the other
    ``sLoopCounter`` fields.
    """
    n_chan, n_samp = data.shape
    parts = [_scan_header(n_samp, n_chan, eval0=eval0, lin=lin, **loop)]
    for c in range(n_chan):
        parts.append(_channel(c, data[c]))
    return b"".join(parts)


def _build_vd(path, measurements: list[dict]) -> None:
    """Write a VD multi-RAID ``.dat``.

    ``measurements`` is a list of ``{'protocol': str, 'acqs': [np.ndarray[n_chan,n_samp], ...]}``;
    each measurement gets an ACQEND terminator scan appended automatically.
    """
    n = len(measurements)
    entries_start = 8
    entries_len = n * 152
    cursor = entries_start + entries_len
    offsets, bodies = [], []
    for m in measurements:
        ptext = m["protocol"].encode("latin-1")
        hdr_len = 4 + len(ptext)
        # each acq is an ndarray, or a dict {"data": ndarray, "lin"/"set_"/"sli"/…: int}
        scan_bytes = b"".join(
            _scan_block(a["data"], **{k: v for k, v in a.items() if k != "data"})
            if isinstance(a, dict) else _scan_block(a)
            for a in m["acqs"]
        )
        scan_bytes += _scan_header(16, 1, eval0=_ACQEND)  # ACQEND terminator
        body = struct.pack("<I", hdr_len) + ptext + scan_bytes
        offsets.append(cursor)
        bodies.append(body)
        cursor += len(body)

    header = struct.pack("<II", 0, n)  # id=0, n_scans=n
    table = b"".join(
        struct.pack("<IIQQ64s64s", i + 1, 1, off, len(body), b"pat", b"prot")
        for i, (off, body) in enumerate(zip(offsets, bodies, strict=True))
    )
    path.write_bytes(header + table + b"".join(bodies))


def _build_vb(path, protocol: str) -> None:
    """Write a VB single-measurement ``.dat`` (header only — k-space unimplemented)."""
    ptext = protocol.encode("latin-1")
    hdr_len = 4 + len(ptext)
    path.write_bytes(struct.pack("<I", hdr_len) + ptext)


pytestmark = pytest.mark.differential


def test_header_vd_fields(tmp_path) -> None:
    p = tmp_path / "img.dat"
    _build_vd(
        p,
        [{"protocol": _ascconv(field=2.89362, base=128, pe=120, contrasts=1,
                               tr_us=5000, te_us=(2500,), flip=40.0, coils=4),
          "acqs": [np.zeros((4, 64))]}],
    )
    hdr = twix_header(p)
    assert hdr["version"] == "vd" and hdr["n_measurements"] == 1 and hdr["vendor"] == "Siemens"
    assert hdr["field_strength_t"] == pytest.approx(2.89362)
    assert hdr["sequence"] == "trufi"
    assert hdr["matrix"] == [128, 120]
    assert hdr["n_contrasts"] == 1
    assert hdr["te_ms"] == pytest.approx([2.5])
    assert hdr["tr_ms"] == pytest.approx([5.0])
    assert hdr["flip_deg"] == pytest.approx([40.0])
    assert hdr["n_coils"] == 4


def test_header_uses_last_measurement(tmp_path) -> None:
    p = tmp_path / "multi.dat"
    _build_vd(
        p,
        [
            {"protocol": _ascconv(field=0.5, seq=r"%AdjSeq%\noise"), "acqs": [np.zeros((2, 8))]},
            {"protocol": _ascconv(field=2.89362), "acqs": [np.zeros((4, 16))]},
        ],
    )
    hdr = twix_header(p)
    assert hdr["n_measurements"] == 2
    assert hdr["field_strength_t"] == pytest.approx(2.89362) and hdr["sequence"] == "trufi"


def test_header_vb_is_header_only(tmp_path) -> None:
    p = tmp_path / "vb.dat"
    _build_vb(p, _ascconv(field=1.494, base=256))
    hdr = twix_header(p)
    assert hdr["version"] == "vb" and hdr["matrix"] == [256, 128]
    assert hdr["field_strength_t"] == pytest.approx(1.494)


def test_header_rejects_non_twix_and_short_files(tmp_path) -> None:
    junk = tmp_path / "junk.dat"
    junk.write_bytes(b"not a twix file, just some random bytes without a protocol")
    with pytest.raises(ValueError):
        twix_header(junk)
    tiny = tmp_path / "tiny.dat"
    tiny.write_bytes(b"\x00\x01")
    with pytest.raises(ValueError):
        twix_header(tiny)


def test_header_of_a_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        twix_header(tmp_path / "absent.dat")


def test_kspace_shape_and_values(tmp_path) -> None:
    p = tmp_path / "img.dat"
    a0 = (np.arange(4 * 64).reshape(4, 64) + 1j * np.arange(4 * 64).reshape(4, 64)).astype(
        np.complex64
    )
    a1 = (a0 + 1000).astype(np.complex64)
    _build_vd(p, [{"protocol": _ascconv(coils=4), "acqs": [a0, a1]}])
    out = TwixStrategy().load(str(p))
    assert out["kspace"].shape == (2, 4, 64) and out["kspace"].dtype == torch.complex64
    np.testing.assert_array_equal(out["kspace"].numpy(), np.stack([a0, a1]))
    assert out["header"]["n_coils"] == 4


def test_loop_counters_are_surfaced_by_name(tmp_path) -> None:
    p = tmp_path / "pc.dat"
    base = np.ones((2, 8), dtype=np.complex64)
    acqs = [
        {"data": base, "lin": 0, "set_": 0, "sli": 3, "ave": 1},
        {"data": base, "lin": 1, "set_": 0, "sli": 3, "ave": 1},
        {"data": base, "lin": 0, "set_": 1, "sli": 3, "ave": 1},
        {"data": base, "lin": 1, "set_": 1, "sli": 3, "ave": 1},
    ]
    _build_vd(p, [{"protocol": _ascconv(coils=2), "acqs": acqs}])
    attrs = read(p).attrs
    names = list(attrs["line_counter_names"])
    lc = np.asarray(attrs["line_counters"])
    col = {n: lc[:, names.index(n)] for n in ("Lin", "Ave", "Sli", "Eco", "Set")}
    np.testing.assert_array_equal(col["Lin"], [0, 1, 0, 1])
    np.testing.assert_array_equal(col["Set"], [0, 0, 1, 1])
    np.testing.assert_array_equal(col["Sli"], [3, 3, 3, 3])
    np.testing.assert_array_equal(col["Ave"], [1, 1, 1, 1])
    assert names[:14] == [
        "Lin", "Ave", "Sli", "Par", "Eco", "Phs", "Rep", "Set", "Seg", "Ida", "Idb", "Idc", "Idd", "Ide",
    ]
    np.testing.assert_array_equal(TwixStrategy().load(str(p))["line_indices"], col["Lin"])


def test_kspace_comes_from_the_imaging_measurement_only(tmp_path) -> None:
    p = tmp_path / "multi.dat"
    _build_vd(
        p,
        [
            {"protocol": _ascconv(seq=r"%AdjSeq%\noise"), "acqs": [np.ones((2, 8), np.complex64)]},
            {"protocol": _ascconv(), "acqs": [np.full((4, 32), 7, np.complex64)]},
        ],
    )
    assert TwixStrategy().load(str(p))["kspace"].shape == (1, 4, 32)


def test_ragged_imaging_lines_raise(tmp_path) -> None:
    p = tmp_path / "ragged.dat"
    a0 = np.zeros((4, 64), dtype=np.complex64)
    a1 = np.zeros((4, 32), dtype=np.complex64)
    _build_vd(p, [{"protocol": _ascconv(), "acqs": [a0, a1]}])
    with pytest.raises(NotImplementedError, match="ragged"):
        TwixStrategy().load(str(p))


def test_vb_kspace_is_refused(tmp_path) -> None:
    p = tmp_path / "vb.dat"
    _build_vb(p, _ascconv())
    with pytest.raises(NotImplementedError, match="VB"):
        TwixStrategy().load(str(p))


# --- DICOM elements: spectramr_io against the pydicom oracle ----------------------------

_DICOM_NAMES = ["MagneticFieldStrength", "PixelSpacing", "Rows", "RepetitionTime", "Manufacturer", "InversionTime"]


def _dicom_file(tmp_path, *, preamble: bool):
    from tests.utils.pydicom_oracle import pyd, require_pydicom

    pydicom = require_pydicom()
    dataset_cls, meta_cls = pyd("pydicom.dataset", "Dataset", "FileMetaDataset")
    (little_endian,) = pyd("pydicom.uid", "ExplicitVRLittleEndian")
    ds = dataset_cls()
    ds.MagneticFieldStrength, ds.RepetitionTime, ds.Rows = 3.0, 500.5, 64
    ds.PixelSpacing, ds.Manufacturer = [0.5, 0.75], "SIEMENS"
    ds.file_meta = meta_cls()
    ds.file_meta.TransferSyntaxUID = little_endian
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    ds.file_meta.MediaStorageSOPInstanceUID = "1.2.3"
    ds.preamble = b"\0" * 128 if preamble else None
    path = tmp_path / "x.dcm"
    pydicom.dcmwrite(path, ds, enforce_file_format=preamble)
    return pydicom, path


def _plain(value):
    """A pydicom value as plain float, int, str, a list of those, or None (the oracle's side)."""
    from pydicom.multival import MultiValue
    from pydicom.valuerep import IS, DSfloat, PersonName

    if isinstance(value, MultiValue):
        values = [_plain(v) for v in value if v != ""]
        return values[0] if len(values) == 1 else (values or None)
    if value is None or value == "":
        return None
    if isinstance(value, DSfloat):
        return float(value)
    if isinstance(value, IS):
        return int(value)
    if isinstance(value, PersonName):
        return str(value) or None
    return value


@pytest.mark.differential
@pytest.mark.parametrize("preamble", [True, False])
def test_forced_dicom_elements_equal_pydicom_with_and_without_a_preamble(tmp_path, preamble):
    from spectramr.data.readers.headers import read_dicom_elements

    pydicom, path = _dicom_file(tmp_path, preamble=preamble)
    ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
    want = {n: _plain(ds[n].value) if n in ds else None for n in _DICOM_NAMES}
    assert read_dicom_elements(path, _DICOM_NAMES, force=True) == want


def test_a_dicom_without_a_preamble_is_refused_unless_forced(tmp_path):
    from spectramr.data.readers.headers import read_dicom_elements

    _, path = _dicom_file(tmp_path, preamble=False)
    with pytest.raises(ValueError, match="DICM"):
        read_dicom_elements(path, ["Rows"])
    assert read_dicom_elements(path, ["Rows"], force=True) == {"Rows": 64}


@pytest.mark.differential
def test_mat_variables_equal_scipy_whosmat(tmp_path) -> None:
    from spectramr.data.readers.headers import mat_variables

    scipy_io = pytest.importorskip("scipy.io")
    path = tmp_path / "a.mat"
    scipy_io.savemat(
        str(path),
        {
            "vol": np.zeros((4, 5, 6)),
            "c": np.zeros((3, 2), np.complex64),
            "s": "hello",
            "i": np.int16(3),
            "b": np.array([True, False]),
        },
    )
    assert mat_variables(path) == scipy_io.whosmat(str(path))


def test_the_container_probes_are_declared_header_symbols() -> None:
    from spectramr.data.readers.headers import HEADER_SYMBOLS

    assert {"list_h5_keys", "resolve_h5_key", "hdf5_info", "hdf5_close_all"} <= set(HEADER_SYMBOLS)
