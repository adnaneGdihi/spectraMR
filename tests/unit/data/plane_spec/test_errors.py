"""PlaneRefused: one refusal that both ``except ValueError`` and ``except NotImplementedError`` see."""

import pickle

import pytest

from spectramr.data.plane_spec.errors import PlaneRefused, unserved_dataset


def _refusal() -> PlaneRefused:
    return PlaneRefused("stage", "Foo", "bar", "no such option")


@pytest.mark.parametrize("base", [ValueError, NotImplementedError, RuntimeError])
def test_each_base_catches_it(base):
    with pytest.raises(base):
        raise _refusal()


def test_fields_and_message_name_the_refusal():
    err = _refusal()
    assert (err.area, err.kind, err.option, err.reason) == ("stage", "Foo", "bar", "no such option")
    assert "stage:Foo.bar" in str(err)


def test_it_survives_pickling_for_a_worker_boundary():
    back = pickle.loads(pickle.dumps(_refusal()))
    assert isinstance(back, PlaneRefused) and back.option == "bar"


@pytest.mark.parametrize("route", ["image_folder", "mrixfields"])
def test_a_route_the_owner_ruled_out_is_refused_by_name(route):
    err = unserved_dataset(route, route)
    assert (err.area, err.kind, err.option) == ("dataset", route, None)
    assert f"does not port {route} (the owner decided)" in str(err)
    assert "data.dataset_type" in str(err)
    assert "no derived options" not in str(err)


def test_another_route_without_options_keeps_the_generic_refusal():
    assert "has no derived options yet" in str(unserved_dataset("x", "x"))
    assert "no YAML spelling serves it" in str(unserved_dataset("x", "x"))
