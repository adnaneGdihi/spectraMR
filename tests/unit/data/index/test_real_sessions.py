import pytest
import yaml

from spectramr.data.index.real_sessions import (
    FOV_KEY,
    protocol_values,
    session_from_file,
    sessions_from_manifest,
)
from tests.unit.data._real_sessions import sessions_config, write_people

_NAMES = ["T1", "FLAIR"]


def test_one_session_per_subject_in_repetition_order(tmp_path):
    people = sessions_from_manifest(str(write_people(tmp_path)), _NAMES)
    assert [s.subject for s in people] == ["0", "1"]
    assert [p.name for p in people[0].files["FLAIR"]] == ["0_FLAIR01.h5", "0_FLAIR02.h5"]


def test_a_subject_lacking_a_contrast_is_refused(tmp_path):
    manifest = write_people(tmp_path)
    with pytest.raises(ValueError, match="lack contrasts"):
        sessions_from_manifest(str(manifest), [*_NAMES, "T2"])


def test_header_wins_and_the_declaration_fills_what_it_lacks(tmp_path):
    people = sessions_from_manifest(str(write_people(tmp_path, ti=False)), _NAMES)
    t1 = sessions_config(tmp_path / "manifest.json").contrasts[0]
    path = people[0].files["T1"][0]
    declared = t1.model_copy(update={"ti_ms": 0.0, "field_t": 3.0, "slice_mm": 9.0})
    values, sources = protocol_values(path, declared, {})
    assert (values["ti_ms"], sources["ti_ms"]) == (0.0, "declared")
    assert (values["field_t"], sources["field_t"]) == (0.3, "header")
    assert values[FOV_KEY] == (240.0, 240.0)
    with pytest.raises(ValueError, match="ti_ms of contrast T1 is in neither"):
        protocol_values(path, t1, {})
    with pytest.raises(ValueError, match="header says tr_ms"):
        protocol_values(path, declared, {"tr_ms": 600.0})


def _session_file(tmp_path, **over):
    doc = {
        "session_version": "1",
        "subject_id": "0",
        "contrasts": {n: {"files": [f"0_{n}01.h5"]} for n in _NAMES},
    } | over
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(doc))
    return tmp_path / "s.yaml"


def test_session_file_reads_files_beside_it(tmp_path):
    write_people(tmp_path)
    session = session_from_file(_session_file(tmp_path, slices=[1]), _NAMES)
    assert session.slices == [1] and session.files["T1"][0] == tmp_path / "0_T101.h5"


@pytest.mark.parametrize(
    ("over", "error"),
    [
        ({"session_version": "2"}, "session_version"),
        ({"extra": 1}, "unknown keys"),
        ({"subject_id": ""}, "subject_id is missing"),
        ({"contrasts": {"T1": {"files": ["0_T101.h5"]}}}, "the arm reads"),
        ({"coil_maps": "guess"}, "coil_maps"),
        ({"contrasts": {n: {"files": ["none.h5"]} for n in _NAMES}}, "no file"),
        ({"contrasts": {n: {"files": [f"0_{n}01.h5"], "tr": 1} for n in _NAMES}}, "unknown keys"),
    ],
)
def test_session_file_refusals(tmp_path, over, error):
    write_people(tmp_path)
    with pytest.raises((ValueError, FileNotFoundError), match=error):
        session_from_file(_session_file(tmp_path, **over), _NAMES)


def test_the_header_angle_is_recorded_and_never_read_as_the_excitation(tmp_path):
    people = sessions_from_manifest(str(write_people(tmp_path)), _NAMES)
    t1 = sessions_config(tmp_path / "manifest.json").contrasts[0]
    path = people[0].files["T1"][0]
    values, sources = protocol_values(path, t1, {})
    assert (values["flip_deg"], sources["flip_deg"]) == (90.0, "declared")
    assert (values["header_flip_deg"], sources["header_flip_deg"]) == (180.0, "header")
    assert protocol_values(path, t1, {"flip_deg": 80.0})[0]["flip_deg"] == 80.0
    with pytest.raises(ValueError, match="flip_deg of contrast T1 is in neither"):
        protocol_values(path, t1.model_copy(update={"flip_deg": None}), {})
