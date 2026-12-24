"""``TABLE_EXAMPLES`` at its own module (split out of ``registry``)."""

from __future__ import annotations

from spectramr.infrastructure.reporting import catalog
from spectramr.infrastructure.reporting.catalog.table_examples import TABLE_EXAMPLES


def test_the_package_exports_the_same_table_examples():
    assert catalog.TABLE_EXAMPLES is TABLE_EXAMPLES


def test_every_example_is_a_frame_and_kwargs_factory_pair():
    for frame, kwargs in TABLE_EXAMPLES.values():
        assert callable(frame) and isinstance(kwargs(), dict)
