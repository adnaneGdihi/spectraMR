import pytest

from spectramr.data.plane.datasets import _scanned_sources as sources
from tests.unit.data.plane.datasets._scanned_helpers import config, tree


def test_people_are_split_by_subject_and_seeded(tmp_path) -> None:
    cfg = config(tree(tmp_path, people=20))
    sets = sources.people_of(cfg, "brain", 3)
    names = {k: {who for who, _ in v} for k, v in sets.items()}
    assert sum(map(len, names.values())) == 20
    assert not names["train"] & names["probe"] and not names["train"] & names["heldout"]
    assert sources.people_of(cfg, "brain", 3) == sets
    assert sources.people_of(cfg, "brain", 4) != sets


def test_scans_of_another_field_are_left_out(tmp_path) -> None:
    cfg = config(tree(tmp_path, field=1.49))
    with pytest.raises(ValueError, match="at 3 T"):
        sources.people_of(cfg, "brain", 0)


def test_voxel_is_the_headers(tmp_path) -> None:
    root = tree(tmp_path, people=1)
    image, voxel = sources.read_slice(f"{root}/multicoil_train/file_brain_AXT1_200_6000000.h5", 1)
    assert image.shape == (64, 64) and voxel == pytest.approx((220 / 64, 220 / 64))
