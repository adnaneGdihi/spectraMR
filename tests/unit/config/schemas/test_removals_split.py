"""The removals table is concatenated from the record-group modules."""

from spectramr.config.schemas.removals import REMOVALS
from spectramr.config.schemas.removals_record import RemovalRecord
from spectramr.config.schemas.removals_records_core import RECORDS as CORE
from spectramr.config.schemas.removals_records_data_physics import RECORDS as DATA_PHYSICS
from spectramr.config.schemas.removals_records_training import RECORDS as TRAINING


def test_removals_is_the_concatenation_of_the_groups() -> None:
    groups = [*CORE, *DATA_PHYSICS, *TRAINING]
    assert list(REMOVALS) == [rec.legacy for rec in groups]
    assert all(isinstance(rec, RemovalRecord) for rec in groups)


def test_record_message_names_the_live_key() -> None:
    rec = RemovalRecord("model.x", "2026-01-01", "Gone.", live="model.y", carry_value=True)
    assert "`model.y`" in rec.message()
    assert rec.mount_path == "model"
