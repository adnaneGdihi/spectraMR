"""An option of ``data.scanner_twin`` left off is absent from the evaluation digest."""

from pydantic import BaseModel

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import drop_options_left_off, stated


def test_the_new_options_left_off_are_not_stated():
    config = ScannerTwinConfigSchema()
    state = config.model_dump(mode="json")
    drop_options_left_off(config, state)
    assert not {"contrast_sets", "item_mix"} & set(state)
    assert all("n_coils" not in scanner for scanner in state["scanners"].values())
    assert state["matrix"] == 128


def test_a_mapping_of_numbers_is_stated():
    class _Numbers(BaseModel):
        names: dict[int, str]

    assert stated(_Numbers(names={3: "csf"})) == {"names": {"3": "csf"}}


def test_an_option_left_off_is_not_stated_inside_a_list_of_a_mapping():
    rows = [{"name": "analytic"}, {"name": "heterogeneous"}]
    config = ScannerTwinConfigSchema(patients=["brain/tumour"], generators={"brain/tumour": rows})
    assert all("fields" not in row for row in stated(config)["generators"]["brain/tumour"])
