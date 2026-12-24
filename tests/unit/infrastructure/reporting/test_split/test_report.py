"""The test pass writes its summary tables and distribution figure, and no HTML page."""

from __future__ import annotations

import pytest

from spectramr.infrastructure.reporting.test_split.report import (
    DISTRIBUTIONS_PNG,
    write_test_outputs,
)

from .test_summary import _rows

pytestmark = pytest.mark.unit


def test_tables_and_figure_without_a_page(tmp_path) -> None:
    _rows(tmp_path)
    figure = write_test_outputs(tmp_path)
    assert figure is not None and (tmp_path / DISTRIBUTIONS_PNG).is_file()
    assert (tmp_path / "summary_by_group.csv").is_file()
    assert not list(tmp_path.glob("*.html"))


def test_no_rows_no_figure(tmp_path) -> None:
    assert write_test_outputs(tmp_path) is None
