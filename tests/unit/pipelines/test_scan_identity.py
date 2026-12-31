"""Who the patient is stays out of what is written, unless the config or the command asks for it."""

from __future__ import annotations

import logging
from pathlib import Path

import pydicom
import pytest
from pydicom.uid import generate_uid
from spectramr_io.testing import dicom

from spectramr.cli.app import main
from spectramr.data.scan_import.convert import unique_stems
from tests.unit.data.scan_import._scans import kspace, write_bruker
from tests.unit.pipelines._scan_arms import arm, infer, text_of

#: What identifies the patient of the source; each value occurs nowhere else.
PERSON = {
    "PatientName": "DOE^JANE",
    "PatientID": "MRN48151623",
    "PatientBirthDate": "19610412",
    "AccessionNumber": "ACC777001",
    "ReferringPhysicianName": "HOUSE^GREGORY",
    "StudyDescription": "KNEE PAIN FOLLOWUP",
    "StudyDate": "20210305",
    "StudyID": "ST99213",
    "StudyInstanceUID": "1.2.826.0.1.424242",
    "FrameOfReferenceUID": "1.2.826.0.1.535353",
}
#: Text elsewhere in the header that can name or date the patient, the site or the machine.
BESIDE = {
    "SeriesDescription": "SDPLANT SMITH", "ProtocolName": "PRPLANT SMITH",
    "InstitutionName": "INPLANT HOSP", "InstitutionAddress": "ADPLANT RD",
    "OperatorsName": "OPPLANT^X", "PatientComments": "PCPLANT", "PhysiciansOfRecord": "PHPLANT^Y",
    "StationName": "STPLANT", "DeviceSerialNumber": "SNPLANT77", "ImageComments": "ICPLANT",
    "RequestedProcedureDescription": "RPPLANT", "PerformedProcedureStepDescription": "PPPLANT",
    "OtherPatientIDs": "OIPLANT", "PatientAddress": "PAPLANT", "SequenceName": "SQPLANT",
    "SoftwareVersions": "SWPLANT", "AcquisitionDate": "19770102", "ContentDate": "19770103",
    "SeriesDate": "19770104", "AcquisitionTime": "112233", "ContentTime": "112234",
}  # fmt: skip
UIDS = ("SOPInstanceUID", "SeriesInstanceUID", "StudyInstanceUID", "FrameOfReferenceUID")
TURN = "processing: {transforms: [{name: canonical_orientation}]}\n"


def _planted(tmp_path: Path) -> tuple[Path, set[str]]:
    """A series whose header, private block, UIDs, file names and folder each carry a plant."""
    folder = dicom.write_series(
        tmp_path / "Smith_FDPLANT", n=3, shape=(5, 6), EchoTime=12.0, **PERSON
    )
    plants = {*PERSON.values(), *BESIDE.values(), "PRIVPLANT", "PVPLANT", "FNPLANT", "FDPLANT"}
    for n, file in enumerate(sorted(folder.iterdir())):
        header = pydicom.dcmread(file)
        for keyword, value in BESIDE.items():
            setattr(header, keyword, value)
        header.private_block(0x0029, "PRIVPLANT", create=True).add_new(0x01, "LO", "PVPLANT")
        header.file_meta.MediaStorageSOPInstanceUID = header.SOPInstanceUID = generate_uid()
        plants |= {str(header[k].value) for k in UIDS}
        header.save_as(folder / f"FNPLANT_{n}.dcm")
        file.unlink()
    return folder, plants


@pytest.fixture(params=["dataset_type: dicom\n", "dataset_type: nifti_paired\n" + TURN])
def data(request) -> str:
    return request.param


@pytest.mark.parametrize("output", ["dicom", "nifti", "h5"])
def test_an_output_names_nobody_by_default(tmp_path, caplog, data, output):
    source, plants = _planted(tmp_path)
    with caplog.at_level(logging.DEBUG):
        result = infer(arm(tmp_path, data, f"{{format: {output}}}"), [source], tmp_path / "out")
    written = sorted(p for p in (tmp_path / "out").rglob("*") if p.is_file())
    slices = [p for p in written if p.suffix == ".dcm"]
    assert len(slices) == (3 if output == "dicom" else 0) and len(written) >= 2
    said = {"summary": str(result), "log": caplog.text}
    said |= {str(p): f"{p} {text_of(p)}" for p in written}
    said |= {f"{p} header": str(pydicom.dcmread(p)) for p in slices}
    assert not {
        (v, where)
        for v in plants
        for where, s in said.items()
        if v in s or v.replace("^", " ") in s
    }
    (key,) = tmp_path.glob("out*key*.json")
    assert "scan-0001" in str(result["outputs"]) and str(source) in key.read_text()
    assert key.stat().st_mode & 0o777 == 0o600
    if output == "dicom":
        first = pydicom.dcmread(slices[0])
        assert first.EchoTime == 12.0 and first.PatientName == "" and first.StudyInstanceUID
        assert result["dicom_series"][0]["identity"] == "none"


def test_a_staged_copy_of_a_numbered_input_keeps_its_number(tmp_path, caplog):
    source, plants = _planted(tmp_path)
    stage = f"staging: {{mode: node_local, root: {tmp_path / 'stage'}, min_free_gb: 0}}\n"
    with caplog.at_level(logging.INFO):
        result = infer(
            arm(tmp_path, "dataset_type: dicom\n" + stage, "{format: h5}"),
            [source],
            tmp_path / "out",
        )
    assert "scan-0001" in str(result["outputs"])
    assert not {v for v in plants for s in (str(result), caplog.text) if v in s}


def test_the_source_identity_is_copied_only_when_asked_and_said_so(tmp_path, caplog, data):
    with caplog.at_level(logging.INFO):
        result = infer(
            arm(tmp_path, data, "{format: dicom, dicom_identity: source}"),
            [_planted(tmp_path)[0]],
            tmp_path / "out",
        )
    first = pydicom.dcmread(next((tmp_path / "out").rglob("*.dcm")))
    assert {k: str(first[k].value) for k in PERSON} == PERSON
    (line,) = [r.getMessage() for r in caplog.records if "dicom_identity: source" in r.getMessage()]
    assert "PatientName" in line and "DOE" not in line
    assert result["dicom_series"][0]["identity"] == "source"


@pytest.mark.parametrize(
    "bad", ["{format: dicom, dicom_identity: all}", "{dicom_identity: source}"]
)
def test_an_identity_that_cannot_be_honoured_is_refused_at_load(tmp_path, bad):
    with pytest.raises(ValueError, match="dicom_identity"):
        arm(tmp_path, "dataset_type: nifti_paired\n", bad)


def test_file_names_take_no_folder_above_the_common_one(tmp_path):
    for parts in ("doe_jane/a/7", "doe_jane/b/7"):
        (tmp_path / parts).mkdir(parents=True)
    stems = unique_stems([tmp_path / "doe_jane" / p / "7" for p in "ab"])
    assert sorted(stems.values()) == ["a_7", "b_7"]
    (tmp_path / "doe_jane" / "s.h5").touch(), (tmp_path / "doe_jane" / "s.dat").touch()
    with pytest.raises(ValueError, match=r"s\.h5.*s\.dat|s\.dat.*s\.h5"):
        unique_stems([tmp_path / "doe_jane" / n for n in ("s.h5", "s.dat")])


def _imported(tmp_path, capsys, *flags):
    for person in ("DOE_JANE", "ROE_RICHARD"):
        (tmp_path / person).mkdir()
        write_bruker(tmp_path / person, kspace())
    out = tmp_path / "store"
    people = [str(tmp_path / p) for p in ("DOE_JANE", "ROE_RICHARD")]
    raw = ["--contrast", "T1", "--readout-axis", "last"]
    assert main(["import-scans", *people, "-o", str(out), *raw, *flags]) in (0, None)
    return out, capsys.readouterr().out


def test_numbered_subjects_keep_folder_names_out_of_the_store(tmp_path, capsys, caplog):
    out, said = _imported(tmp_path, capsys, "--subjects", "numbered")
    files = [p for p in out.rglob("*") if p.is_file()]
    everything = " ".join([*(str(p.relative_to(out)) for p in files), *(text_of(p) for p in files)])
    assert "DOE" not in everything and "ROE" not in everything
    assert "sub-0001" in everything and "sub-0002" in everything
    (key,) = tmp_path.glob("*key*.json")
    assert str(key) in said and "DOE_JANE" in key.read_text() and not key.stat().st_mode & 0o077


def test_folder_subjects_say_that_folder_names_are_written(tmp_path, capsys):
    out, said = _imported(tmp_path, capsys)
    assert "DOE_JANE" in (out / "manifest.json").read_text()
    assert "folder names are written into the outputs" in said
