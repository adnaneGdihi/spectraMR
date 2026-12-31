"""What a mapping strategy adds for varied acquisitions: the batch's ``acquisition_vector``, withheld
contrasts, and the likelihood of the maps' log errors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from spectramr.core.scan_blocks import setting_column
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.protocol_policy import PROTOCOL_POLICIES
from spectramr.models.losses.elementary import shared_loss
from spectramr.models.multi_param.acquisition_embedding import ACQUISITION_EXTRAS

from .multi_param_terms import log_of, lookup, table_field

__all__ = [
    "LIKELIHOODS",
    "check_network",
    "draw_present",
    "likelihood_error",
    "log_var_of",
    "map_std",
    "read_acquisition",
    "read_neighbors",
]

#: ``training.multi_parameter.likelihood`` to the registered loss's ``base_loss_type``.
LIKELIHOODS = {"gaussian": "l2", "laplace": "l1"}


#: ``training.multi_parameter.withheld_acquisition`` to the column of ``acquisition_vector``.
_WITHHELD = {
    "b_value": setting_column("b_ms_um2"),
    "echo_train": setting_column("echo_train_100"),
}


def check_network(network: Any, cfg: Any) -> None:
    """A likelihood trains the network's variance outputs; neither works without the other."""
    likelihood = getattr(cfg, "likelihood", "none")
    if getattr(network, "predicts_variance", False) != (likelihood != "none"):
        raise ValueError(
            f"training.multi_parameter.likelihood={likelihood!r} and model_kwargs.uncertainty "
            "must be set together: one without the other leaves the variance untrained or absent"
        )
    if getattr(cfg, "contrast_dropout", 0.0) and not getattr(network, "reads_presence", False):
        raise ValueError(
            "training.multi_parameter.contrast_dropout needs a network that takes 'present'; "
            f"{type(network).__name__} does not"
        )
    if (scan := getattr(cfg, "scan_policy", None)) is None:
        return
    if unknown := sorted(set(scan.policies) - set(PROTOCOL_POLICIES)):
        raise ValueError(
            f"training.multi_parameter.scan_policy.policies {unknown} are unknown; "
            f"known {sorted(PROTOCOL_POLICIES)}"
        )
    if likelihood == "none" or not getattr(cfg, "contrast_dropout", 0.0):
        raise ValueError(
            "training.multi_parameter.scan_policy needs a likelihood (the uncertainty it reads) "
            "and contrast_dropout (a network that has seen partial sessions)"
        )


def read_acquisition(
    batch: Any, device: torch.device, extras: Sequence[str] = (), withheld: Sequence[str] = ()
) -> torch.Tensor:
    """``[B, N_c, 12 + len(extras)]``; an extra comes from the batch's ``acquisition_params``, one
    row a contrast, and a row without it reads its default."""
    value = read_batch_field(batch, "acquisition_vector")
    if value is None:
        raise ValueError(
            "the network is conditioned on each contrast's acquisition; the batch lacks "
            "'acquisition_vector' [B, N_c, 12]"
        )
    value = value.to(device, non_blocking=True)
    if withheld:
        value = value.clone()
        value[..., [_WITHHELD[name] for name in withheld]] = 0.0
    if not extras:
        return value
    table = read_batch_field(batch, "acquisition_params")
    if table is None or len(table) != value.shape[1]:
        raise ValueError(
            "model_kwargs.acquisition_extras needs batch['acquisition_params'] with one row a "
            "contrast"
        )
    columns = []
    for name in extras:
        key, default, scaled = ACQUISITION_EXTRAS[name]
        found = [
            table_field(table, i, key, value.shape[0], value.device, default)
            for i in range(len(table))
        ]
        columns.append(scaled(torch.stack(found, dim=1)))
    return torch.cat([value, torch.stack(columns, dim=-1)], dim=-1)


def read_neighbors(batch: Any, device: torch.device) -> torch.Tensor:
    value = read_batch_field(batch, "neighbor_contrasts")
    if value is None:
        raise ValueError(
            "model_kwargs.neighbor_slices needs batch['neighbor_contrasts'] "
            "(data.scanner_twin.item: stack)"
        )
    return value.to(device, non_blocking=True)


def draw_present(
    batch: int, contrasts: int, p: float, device: torch.device, among: torch.Tensor | None = None
) -> torch.Tensor:
    """``[B, N_c]``: each contrast withheld with probability ``p``, at least one kept, no host sync.
    ``among`` ``[B, N_c]`` 1 for a contrast the item holds: only those are kept."""
    keep = torch.rand(batch, contrasts, device=device) >= p
    rescue = torch.zeros_like(keep)
    if among is None:
        pick = torch.randint(contrasts, (batch, 1), device=device)
    else:
        keep = keep & (among > 0)
        pick = (torch.rand(batch, contrasts, device=device) * among).argmax(1, keepdim=True)
    rescue.scatter_(1, pick, True)
    return (keep | (rescue & ~keep.any(1, keepdim=True))).float()


def log_var_of(pred: dict[str, torch.Tensor], name: str) -> torch.Tensor | None:
    return (
        lookup(pred, f"{name}_log_var") if name in ("pd", "adc") else pred.get(f"{name}_ms_log_var")
    )


def likelihood_error(
    kind: str,
    value: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
    name: str,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Negative log likelihood of the log map error, its mean weighted by ``weights``."""
    loss = shared_loss("uncertainty", base_loss_type=LIKELIHOODS[kind])
    return loss(log_of(value, name), log_of(target, name), log_var, weight=weights)


def map_std(log_var: torch.Tensor, kind: str) -> torch.Tensor:
    """Standard deviation of the log error: a Laplace law of scale ``b`` has variance ``2 b^2``."""
    var = log_var.clamp(-10.0, 10.0).exp()
    return (var * (2.0 if kind == "laplace" else 1.0)).sqrt()
