"""validate_plane_spec: the Rust decision, raised as PlaneRefused; loud without the extension."""

import pytest

from spectramr.core import native_extension
from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.data.plane_spec.spec import build_plane_spec
from spectramr.data.plane_spec.validate import plane_table, validate_plane_spec
from tests.unit.data.plane_spec._settings import make_settings


@pytest.fixture(scope="module")
def spec():
    return build_plane_spec(make_settings())


def test_without_the_extension_it_raises_import_error(spec, monkeypatch):
    monkeypatch.setattr(native_extension, "spectramr_io", None)
    with pytest.raises(ImportError, match="plane_spec_check"):
        validate_plane_spec(spec)


def test_a_rust_refusal_is_a_plane_refused_naming_the_offender(spec):
    pytest.importorskip("spectramr_io")
    rules = {"made.up": 1}
    bad = type(spec)(**{**{n: getattr(spec, n) for n in spec.__dataclass_fields__}, "rules": rules})
    with pytest.raises(PlaneRefused, match=r"made\.up") as err:
        validate_plane_spec(bad)
    assert (err.value.area, err.value.kind, err.value.option) == ("rule", "made.up", None)


def test_the_listing_has_the_contract_shape():
    pytest.importorskip("spectramr_io")
    for area, rows in plane_table().items():
        for kind, row in rows.items():
            assert set(row) == {"status", "options", "reason"}, (area, kind)
            assert row["status"] in {"served", "python_step", "planned", "refused"}
