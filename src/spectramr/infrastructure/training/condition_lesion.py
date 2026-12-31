"""Inside-lesion rows of one probe or held-out pass, and the lesion ADC of each patient.

One row per scan with a lesion: the NMSE inside the mask and the mean inside it, for the network,
the zero-filled input and the target, and ``cnr``, how visible the lesion is in that scan (for a
tissue map, in the contrast of its session that shows it best; 0 when the batch does not say). A healthy patient has no row, never a zero. A patient's ADC
follows from its scans at two b-values by the log-linear fit, and ``adc_mae`` grades it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from spectramr.core.metrics.region_metrics import lesion_region_scores
from spectramr.core.metrics.registry import get_metric
from spectramr.infrastructure.distributed.pass_gather import gather_over_data_ranks
from spectramr.infrastructure.physics.signal_models.diffusion_models import fit_adc_loglinear
from spectramr.infrastructure.physics.signal_models.spin_echo_maps import MIN_B_SPREAD

__all__ = ["LesionRows", "lesion_adc"]

_COLUMNS = ("nmse", "nmse_input", "mean", "mean_input", "mean_target", "b_value", "cnr")


class LesionRows:
    """Device columns per batch; one host transfer at the end of the pass. ``scanners`` names the
    scanner of each ``condition_index``."""

    def __init__(self, scanners: Sequence[str] = ()) -> None:
        self._scanners = scanners
        self._ids: list[tuple[str, str]] = []
        self._columns: list[torch.Tensor] = []
        #: Per row, its item's place in this rank's pass; a batch adds one block of rows per map.
        self._items: list[int] = []
        self._batch_start = self._batch_end = 0

    def start_batch(self, items: int) -> None:
        """The rows observed from here on belong to the next ``items`` items of the pass."""
        self._batch_start, self._batch_end = self._batch_end, self._batch_end + items

    def observe(
        self,
        prediction: torch.Tensor,
        input_batch: torch.Tensor,
        target: torch.Tensor,
        batch: Any,
        map_name: str | None = None,
    ) -> None:
        """``map_name`` marks a tissue map in its own unit: no item scale, no b-value."""
        mask = batch.get("lesion_mask")
        if mask is None:
            return
        device = prediction.device
        mask = mask.to(device, non_blocking=True)
        scale = None if map_name else batch["scale"].to(device, non_blocking=True)
        network = lesion_region_scores(prediction, target, mask, scale=scale)
        zero = lesion_region_scores(input_batch, target, mask, scale=scale)
        contrasts = [map_name] * len(batch["subject_id"]) if map_name else batch["contrast"]
        b_values = mask.new_zeros(mask.shape[0]) if map_name else batch["b_values"]
        cnr = batch.get("lesion_cnr")
        if cnr is None:
            cnr = mask.new_zeros(mask.shape[0], 1)
        cnr = cnr.to(device, non_blocking=True)
        strongest = cnr.gather(1, cnr.abs().argmax(1, keepdim=True))[:, 0]
        self._ids += list(zip(batch["subject_id"], contrasts, strict=True))
        self._items += range(self._batch_start, self._batch_start + mask.shape[0])
        cell = batch.get("condition_index")
        cell = mask.new_full((mask.shape[0],), -1) if cell is None else cell.reshape(-1)
        self._columns.append(
            torch.stack(
                [
                    network["lesion_nmse"],
                    zero["lesion_nmse"],
                    network["lesion_mean_prediction"],
                    zero["lesion_mean_prediction"],
                    network["lesion_mean_target"],
                    b_values.to(device, non_blocking=True).double(),
                    strongest.double(),
                    cell.to(device, non_blocking=True).double(),
                ],
                dim=1,
            )
        )

    def rows(self) -> list[dict[str, Any]]:
        """Host rows of the scans whose mask is not empty."""
        return [row for _, row in self._numbered()]

    def pass_rows(self, *, shared: bool) -> list[dict[str, Any]]:
        """:meth:`rows` of the whole pass on every data-parallel rank, by item. ``shared``: each rank
        scored its own share; otherwise each scored the pass, and its own rows are all of them."""
        if not shared:
            return self.rows()
        held = gather_over_data_ranks(self._numbered())
        # Rank r's j-th item is item r + j * world of the pass (``EpochShare``).
        placed = [((item, rank), row) for rank, rows in enumerate(held) for item, row in rows]
        return [row for _, row in sorted(placed, key=lambda entry: entry[0])]

    def _numbered(self) -> list[tuple[int, dict[str, Any]]]:
        if not self._columns:
            return []
        values = torch.cat(self._columns).tolist()
        return [
            (
                item,
                {
                    "subject_id": subject,
                    "protocol": protocol,
                    **dict(zip(_COLUMNS, row[:-1], strict=True)),
                    **({"scanner": self._scanners[int(row[-1])]} if self._scanners else {}),
                },
            )
            for item, (subject, protocol), row in zip(self._items, self._ids, values, strict=True)
            if math.isfinite(row[4])
        ]


def lesion_adc(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per patient and scanner with scans at two b-values: ADC (mm^2/s) of the target, network and
    input."""
    by_subject: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row["protocol"].startswith("dwi"):
            by_subject.setdefault((row["subject_id"], row.get("scanner", "")), []).append(row)
    out = []
    grade = get_metric("adc_mae")
    for (subject, scanner), scans in sorted(by_subject.items()):
        low, high = min(scans, key=lambda r: r["b_value"]), max(scans, key=lambda r: r["b_value"])
        if high["b_value"] - low["b_value"] < MIN_B_SPREAD:
            continue
        signals = torch.tensor(
            [[scan[key] for scan in (low, high)] for key in ("mean_target", "mean", "mean_input")],
            dtype=torch.float64,
        )
        fitted, _ = fit_adc_loglinear(
            signals[..., None, None], torch.tensor([low["b_value"], high["b_value"]])
        )
        # The fit floors a signal that is not positive; such a mean has no ADC.
        fitted = fitted.where((signals > 0).all(1)[:, None, None, None], math.nan)
        target, network, zero = fitted.split(1)
        out.append(
            {
                "subject_id": subject,
                **({"scanner": scanner} if scanner else {}),
                "adc_target": target.item(),
                "adc_network": network.item(),
                "adc_input": zero.item(),
                "adc_error_network": grade(network, target),
                "adc_error_input": grade(zero, target),
            }
        )
    return out
