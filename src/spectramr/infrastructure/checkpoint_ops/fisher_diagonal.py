"""``fisher_diagonal``: the Fisher information diagonal of a released model (SPEC-LIFECYCLE-001 F5)."""

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn
from torch.func import functional_call, grad, vmap

from spectramr.config.schemas.checkpoint_ops.consolidation import FisherSchema
from spectramr.config.schemas.enums import LifecycleStage
from spectramr.infrastructure.checkpoint_ops import consolidation_support as support
from spectramr.infrastructure.checkpoint_ops.consolidation_reports import FisherReport
from spectramr.infrastructure.checkpoint_ops.registry import register_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.types import OperationContext, OperationResult

_CHUNK = 8  # samples whose gradients are materialised at once


class MissingTargetError(ValueError):
    """A Fisher batch carries no ``target``."""


class NoGradientPathError(RuntimeError):
    """The model's forward does not build an autograd graph, so every gradient would be zero."""


class _Scored(nn.Module):
    """``forward`` on ``model``, so ``functional_call`` swaps ``model``'s parameters under it."""

    def __init__(self, model: nn.Module, forward: Callable[[torch.Tensor], torch.Tensor]) -> None:
        super().__init__()
        self.model = model
        self._forward = forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward(x)


class DiagonalFisherEstimator:
    """Mean over samples of the squared per-sample gradient of ``0.5 * sum((f(x) - y) ** 2)``."""

    def __init__(
        self,
        model: nn.Module,
        *,
        num_samples: int,
        forward: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        """Built once, inside ``FisherDiagonal.run`` (rule 26), on the winner's weights.

        ``forward`` is the inference strategy's ``forward_tensor`` on ``model``.
        SPEC-LIFECYCLE-001 F5. Host-side, once per operation.
        """
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        self._model, self._num_samples = model, num_samples
        self._scored = _Scored(model, forward)
        self._strategy = type(getattr(forward, "__self__", forward)).__name__

    def _per_sample_loss(self, params, buffers, x, y):
        out = functional_call(self._scored, (params, buffers), (x.unsqueeze(0),))
        diff = out - y.unsqueeze(0)
        if diff.is_complex():
            diff = torch.view_as_real(diff)
        return 0.5 * (diff**2).sum()

    def estimate(self, batches: Iterable[dict[str, Any]]) -> tuple[dict[str, torch.Tensor], int]:
        """Float32 diagonal per parameter name and the sample count; stops after ``num_samples``.

        Raises ``MissingTargetError`` for a batch without ``target`` and ``ValueError`` when the
        loader holds fewer samples than asked. SPEC-LIFECYCLE-001 F5. One vmapped per-sample
        backward per chunk, offline; the only host read is the count check after the loop.
        """
        model = self._model.eval()
        device = next(model.parameters()).device
        params = {f"model.{k}": v.detach() for k, v in model.named_parameters() if v.requires_grad}
        buffers = {f"model.{k}": v.detach() for k, v in model.named_buffers()}
        per_sample = vmap(
            grad(self._per_sample_loss), in_dims=(None, None, 0, 0), chunk_size=_CHUNK
        )
        total = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in params.items()}
        seen, checked = 0, False
        for batch in batches:
            if seen >= self._num_samples:
                break
            if "target" not in batch:
                raise MissingTargetError(
                    f"fisher_diagonal needs a 'target' in every batch; got {sorted(batch)}"
                )
            x = batch["input"][: self._num_samples - seen].to(device)
            y = batch["target"][: x.shape[0]].to(device)
            if not checked:
                if not self._scored(x[:1]).requires_grad:
                    raise NoGradientPathError(
                        f"{self._strategy}.forward_tensor builds no autograd graph"
                    )
                checked = True
            grads = per_sample(params, buffers, x, y)
            for k, g in grads.items():
                total[k] += g.float().pow(2).sum(0)
            seen += x.shape[0]
        if seen < self._num_samples:
            raise ValueError(
                f"fisher_diagonal asked for {self._num_samples} samples; the loader gave {seen}"
            )
        return {k.removeprefix("model."): v / seen for k, v in total.items()}, seen


@register_checkpoint_op(
    "fisher_diagonal",
    stage=LifecycleStage.CONSOLIDATE,
    config=FisherSchema,
    report=FisherReport,
    loaders=("train",),
    needs_model=True,
    required_witnesses=("operation_declaration_resolves",),
)
class FisherDiagonal:
    max_sources = 1

    def run(self, ctx: OperationContext) -> OperationResult:
        """Load the source's released part into ``ctx.model``, estimate the diagonal, stamp it.

        SPEC-LIFECYCLE-001 F5. Output ``ops["fisher_diagonal"] = {"diag", "num_samples"}``; the
        weights are ``released_part(source)``, never the raw ``generator`` by default.
        ``FisherReport`` out. Offline: ``num_samples`` per-sample backward passes.
        """
        cfg: FisherSchema = ctx.config  # type: ignore[assignment]
        source = ctx.sources[0]
        part = support.load_released(ctx, 0)
        diag, seen = DiagonalFisherEstimator(
            ctx.model, num_samples=cfg.num_samples, forward=support.require_forward(ctx)
        ).estimate(
            ctx.loaders["train"]
        )
        manifest = source["meta"]["manifest"]
        lifecycle = {**(manifest.get("lifecycle") or {}), "released_part": part}
        state = {
            **source,
            "meta": {**source["meta"], "manifest": {**manifest, "lifecycle": lifecycle}},
            "ops": {
                **source.get("ops", {}),
                "fisher_diagonal": {
                    "diag": diag,
                    "num_samples": torch.tensor(seen, dtype=torch.long),
                },
            },
        }
        report = FisherReport(
            num_samples=seen,
            released_part_used=part,
            n_params=sum(v.numel() for v in diag.values()),
            trace=float(sum(v.sum() for v in diag.values())),
        )
        return OperationResult(state=state, report=report)  # type: ignore[arg-type]
