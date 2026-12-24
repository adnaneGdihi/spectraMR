"""The solves of a validation pass, for a strategy whose generator may be a solver."""

from __future__ import annotations

from spectramr.core.module_utils import unwrap_model

__all__ = ["SolveReportMixin"]


class SolveReportMixin:
    """Clears and reads the counts a generator with ``take_solve_report`` keeps."""

    def reset_validation_metrics(self) -> None:
        """Also start the pass's solve counts at zero; a pass that failed never reported its own."""
        super().reset_validation_metrics()  # type: ignore[misc]
        model = unwrap_model(getattr(getattr(self, "env", None), "generator", None))
        if clear := getattr(type(model), "clear_solve_report", None):
            clear(model)

    def validation_record(self) -> dict[str, float]:
        """What the solver counted over this validation pass; empty for a network."""
        model = unwrap_model(self.env.generator)  # type: ignore[attr-defined]
        take = getattr(type(model), "take_solve_report", None)
        return {} if take is None else take(model)
