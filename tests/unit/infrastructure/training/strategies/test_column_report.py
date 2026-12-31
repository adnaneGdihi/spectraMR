"""``ColumnsReport`` reports whatever its function returns."""

from spectramr.infrastructure.training.strategies.column_report import ColumnsReport


def test_the_columns_are_the_functions_return() -> None:
    assert ColumnsReport(lambda ctx: {"x": ctx}).report(2.0) == {"x": 2.0}
