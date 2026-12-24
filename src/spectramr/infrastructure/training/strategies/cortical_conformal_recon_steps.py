"""Loss body of CorticalConformalReconStrategy, moved out of the class file."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies.cortical_flatten import (
    disk_laplacian,
    flatten_pair_to_disk,
)
from spectramr.infrastructure.training.strategies.loss_folding import (
    scheduled_overrides,
)
from spectramr.infrastructure.training.strategies.loss_folding_apply import (
    fold_builder_image_losses,
)


def cortical_conformal_losses(
    self: Any,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    epoch: int,
    **kwargs: Any,
) -> dict[str, torch.Tensor]:
    del epoch
    batch = kwargs.get("batch", {})
    x_disk, y_disk = flatten_pair_to_disk(
        input_batch,
        target_batch,
        read_batch_field(batch, "cortex_flatten_grid"),
        type(self).__name__,
    )

    recon = self.generator_model(x_disk)
    recon_loss = F.l1_loss(recon, y_disk)
    u = batch.get("conformal_factor")
    if isinstance(u, torch.Tensor):
        u = u.to(input_batch.device)
        curv_residual = (
            (disk_laplacian(recon) - torch.exp(-2.0 * u) * disk_laplacian(y_disk))
            .pow(2)
            .mean()
        )
    else:
        # Without u we still penalise differential disagreement of
        # the Laplacian — a weaker but still useful prior.
        curv_residual = (disk_laplacian(recon) - disk_laplacian(y_disk)).pow(2).mean()
    out = {
        "g_total_loss": self._live_loss_weight("l1") * recon_loss
        + self.lambda_curv * curv_residual,
        "cortical_recon": recon_loss.detach(),
        "cortical_conformal_curvature": curv_residual.detach(),
    }
    aux = fold_builder_image_losses(
        getattr(self.env, "losses", None),
        self._weight_table,
        scheduled_overrides(self),
        recon,
        y_disk,
        out,
        inline_managed=self.inline_losses,
        iteration=resolve_loop_iteration(self),
    )
    if aux is not None:
        out["g_total_loss"] = out["g_total_loss"] + aux
    return out
