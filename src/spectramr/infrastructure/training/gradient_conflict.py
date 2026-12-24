"""Loss-term gradient conflict, every ``logging.intervals.histogram`` steps (opt-in).

Before the backward, each weighted term's gradient w.r.t. the scoped parameters is taken
with ``torch.autograd.grad`` (never writing ``.grad``, so the optimizer step is unchanged)
and the K x K Gram matrix is kept on device: pairwise cosines (negative = the terms pull
apart) and norm ratios, with the loss scale and accumulation divide cancelling. Peak extra
memory, on every rank on sampled steps, is K full gradient sets of the scope (K x its
parameter count x dtype size; under FSDP2 the unsharded count), bounded by ``max_terms`` and
``scope: module``. Every rank measures its own batch share (rank-local) with the same extra
backwards in the same order, so collectives inside them pair; the writer rank alone writes.
Per sampled closure: a failure consensus (one host read; multi-rank, one all-reduce) after a
term agreement (multi-rank, one all-reduce). Under FSDP2 the extra backwards re-gather the
units about K times and the rest of the step runs without backward prefetch (the first one's
``finalize_backward`` clears it). ``gradient_conflict_admissibility.py`` decides;
``gradient_conflict_inputs.py`` picks the inputs and keeps the ranks paired.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.core.seeding import seed_stamp
from spectramr.core.step0_probe import armed, is_graph_connected
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.training import gradient_conflict_inputs as gci
from spectramr.infrastructure.training.gradient_conflict_admissibility import (
    gradient_conflict_admission,
    single_process_admission,
    unsafe_backward_modules,
)

logger = logging.getLogger(__name__)

CSV_NAME = "gradient_conflict.csv"
FIELDS = (
    "iteration", "step_name", "term_i", "term_j", "cos", "norm_i", "norm_j", "ratio",
    "n_params", "scope", "world_size", "reduction",
)  # fmt: skip


def declares_loss_terms(strategy_cls: type) -> bool:
    """Whether the class declares, or inherits, ``reports_loss_terms = True``.

    Inherited: a subclass that adds an unreported term fails the per-step sum check
    loudly at the first sampled step, so it opts out with ``reports_loss_terms = False``.
    """
    return getattr(strategy_cls, "reports_loss_terms", False) is True


class GradientConflict:
    """A loss-term sink and closure observer, armed by :meth:`step` on sampled iterations."""

    def __init__(
        self,
        run_dir: str | Path,
        interval: int,
        *,
        scope: str = "all",
        module: str | None = None,
        max_terms: int = 8,
        config: Any = None,  # the run's settings; None admits a single process only
    ) -> None:
        self.world_size = world = RankUtility.get_world_size()
        verdict = (single_process_admission(world) if config is None
                   else gradient_conflict_admission(config, world_size=world))  # fmt: skip
        if not verdict.admitted:
            raise RuntimeError(f"logging.diagnostics.gradient_conflict is refused: "
                               f"{verdict.reason}. Disable it for this arm.")  # fmt: skip
        # Every rank measures (its collectives must pair); one writes.
        self.writes = RankUtility.get_rank() == verdict.writer_rank
        self.strategy = "none" if config is None else config.parallel.strategy
        if scope not in ("all", "module") or (scope == "module") != bool(module):
            raise ValueError(f"gradient_conflict: scope={scope!r} with module={module!r}")
        self.path = Path(run_dir) / "analysis" / "gradient_logs" / CSV_NAME
        self.interval, self.scope, self.module, self.max_terms = (
            int(interval), scope, module, int(max_terms),
        )  # fmt: skip
        self._warned: set[str] = set()
        self._reset_step()

    @classmethod
    def from_config(
        cls, config: Any, run_dir: str | Path | None, strategy: Any, generator: Any
    ) -> GradientConflict | None:
        """The recorder an arm declares, or None when it is off; raises on any misfit."""
        cfg = config.logging.diagnostics.gradient_conflict
        if cfg.enabled is not True:
            return None
        if run_dir is None:
            raise ValueError("logging.diagnostics.gradient_conflict needs a run output directory")
        if not declares_loss_terms(type(strategy)):
            raise ValueError(
                f"logging.diagnostics.gradient_conflict is enabled, but {type(strategy).__name__} "
                "does not declare reports_loss_terms: its loss terms never reach the recorder. "
                "Disable it, or report the terms (_stack_components / report_weighted_terms) "
                "and declare reports_loss_terms = True on the class."
            )
        rec = cls(run_dir, config.logging.intervals.histogram, scope=cfg.scope, module=cfg.module,
                  max_terms=cfg.max_terms, config=config)  # fmt: skip
        if generator is not None:  # on every rank: a bad scope or hook fails before step 0
            rec._scoped(generator)
        return rec

    # -- arming ---------------------------------------------------------------------------
    def _reset_step(self) -> None:
        self._terms: list[tuple[str, torch.Tensor]] = []
        self._names_seen: dict[str, int] = {}
        self._value_sum: torch.Tensor | None = None
        self._reported = 0
        self._pending: list[tuple[str, list[str], int, torch.Tensor]] = []

    @contextmanager
    def step(self, iteration: int, tb_writer: Any = None) -> Iterator[None]:
        """Arm for one iteration when it is sampled; measure, then write once on exit."""
        if iteration % self.interval != 0:
            yield
            return
        self._reset_step()
        try:
            with armed(self):
                yield
            if self._reported == 0:
                raise RuntimeError(
                    "gradient_conflict: the strategy declares reports_loss_terms, but no "
                    f"loss term was reported at iteration {iteration}."
                )
            self._flush(iteration, tb_writer)
        finally:
            self._reset_step()  # a stale term would keep the step's graph alive

    # -- sink -----------------------------------------------------------------------------
    def observe_term(
        self,
        name: str,
        value: Any,
        weight: Any,
        *,
        grad_enabled: bool,
        zero_cause: Callable[[], str],
    ) -> None:
        """Keep ``weight * value`` graph-attached; a no_grad (logging) stack is not the objective."""
        del zero_cause
        if not grad_enabled:
            return
        self._reported += 1
        weighted = weight * value
        if isinstance(weighted, torch.Tensor):
            # Same promotion and order as _stack_components' float32-seeded total.
            seed = self._value_sum
            if seed is None:
                seed = torch.zeros((), device=weighted.device)
            self._value_sum = seed + weighted.detach()
        if isinstance(weight, (int, float)) and weight == 0:
            return
        if is_graph_connected(weighted):
            k = self._names_seen[name] = self._names_seen.get(name, 0) + 1
            self._terms.append((name if k == 1 else f"{name}#{k}", weighted))

    # -- closure observer -----------------------------------------------------------------
    def _scoped(self, model: Any) -> list[torch.nn.Parameter]:
        root = unwrap_model(model)
        if self.scope == "module":
            try:
                root = root.get_submodule(self.module)
            except AttributeError as exc:
                raise ValueError(
                    f"logging.diagnostics.gradient_conflict.module={self.module!r} is not a "
                    f"submodule of {type(root).__name__}: {exc}"
                ) from exc
        params = [p for p in root.parameters() if p.requires_grad]
        if not params:
            raise ValueError(f"gradient_conflict: scope {self.scope!r} has no trainable parameter")
        hooked = unsafe_backward_modules(root)
        if hooked:
            raise ValueError(
                f"logging.diagnostics.gradient_conflict: backward hooks on {hooked[:5]} would fire "
                "once per loss term on a sampled step (autograd.grad), changing what they "
                "accumulate or running a collective on one rank. Disable the diagnostic for "
                "this model, or narrow scope.module to a submodule without them."
            )
        return params

    def _inputs(self, model: Any, terms: list[tuple[str, torch.Tensor]]) -> list[torch.Tensor]:
        """The tensors to differentiate: the scoped parameters, FSDP2's unsharded leaves."""
        params = self._scoped(model)
        if self.strategy == "fsdp":
            params = gci.fsdp_unsharded_leaves(unwrap_model(model), params)
        gci.check_graph_leaves(params, [t for _, t in terms])
        return params

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning("gradient_conflict: %s (warned once per run)", message)

    def after_closure(
        self, *, name: str, model: Any, loss: Any, scaler: Any, global_step: int
    ) -> None:
        """Measure the terms this closure reported, then release them (per closure: G and D apart).

        Multi-rank, a failure is shared before it raises, at two points: with the term
        agreement before the extra backwards, and after them (the measurement, the sum check).
        """
        del global_step
        terms, total = self._terms, self._value_sum
        self._terms, self._names_seen, self._value_sum = [], {}, None
        error, prep = None, None
        if total is not None and isinstance(loss, torch.Tensor):
            try:  # local only: no collective runs before the agreement
                prep = self._prepare(name, model, loss, scaler, terms, total)
            except Exception as exc:  # re-raised below, on every rank
                error = exc
        if self.world_size > 1:  # before any branch a rank could take alone
            sig = gci.term_signature([n for n, _ in terms], has_total=total is not None,
                                     has_loss=isinstance(loss, torch.Tensor), has_model=model is not None)
            gci.agree_on_terms(len(terms), sig, step=name, error=error)  # fmt: skip
        elif error is not None:
            raise error
        if prep is None:
            if total is None and self._reported:
                self._warn_once("scalar", f"step {name!r} reported only non-tensor terms")
            return
        head, gram, params = prep
        mismatch = None
        try:
            if params:
                gci.accumulate_gram(gram, [t * head[0] for _, t in terms], params)
            packet = torch.cat([torch.stack(head), gram.reshape(-1)])
            self._pending.append((name, [n for n, _ in terms], sum(p.numel() for p in params), packet))
            mismatch = gci.sum_mismatch(head[1], head[2])
        except Exception as exc:  # a failure among FSDP2's gathers can only be the transport's
            error = exc
        gci.fail_together(error, mismatch, step=name,
                          flag_reason=lambda: gci.sum_mismatch_message(name, *map(float, head[1:3])))  # fmt: skip

    def _prepare(self, name, model, loss, scaler, terms, total) -> tuple[list, torch.Tensor, list]:
        """Everything before the extra backwards: ``([scale, loss, total], gram, inputs)``."""
        if self.writes:  # checked while measuring, so a stale CSV stops every rank
            gci.check_csv_header(self.path, (*FIELDS, *seed_stamp()))
        if len(terms) > self.max_terms:
            raise ValueError(
                f"gradient_conflict: step {name!r} sums {len(terms)} weighted terms "
                f"({[n for n, _ in terms]}), above max_terms={self.max_terms}."
            )
        dev = total.device
        one = torch.ones((), device=dev)
        scale = scaler.scale(one) if scaler is not None else one
        head = [t.detach().float().to(dev).reshape(()) for t in (scale, loss, total)]
        gram = torch.zeros((len(terms), len(terms)), device=dev)
        if len(terms) < 2:
            self._warn_once(
                "pair", f"step {name!r} has {len(terms)} measurable term(s); no pair to compare"
            )
            return head, gram, []
        if model is None:
            raise ValueError(f"gradient_conflict: step {name!r} carries no model")
        return head, gram, self._inputs(model, terms)

    # -- output ---------------------------------------------------------------------------
    def _flush(self, iteration: int, tb_writer: Any) -> None:
        if not self._pending:
            return
        host = torch.cat([p for *_, p in self._pending]).cpu().tolist()  # the one host transfer
        rows, tb, offset = [], {}, 0
        for name, names, n_params, packet in self._pending:
            k = len(names)
            scale, _loss, _total, *flat = host[offset : offset + packet.numel()]
            offset += packet.numel()
            g = [flat[i * k : (i + 1) * k] for i in range(k)]
            norms = [math.sqrt(g[i][i]) / scale if g[i][i] >= 0 else math.nan for i in range(k)]
            for i in range(k):
                for j in range(i + 1, k):
                    den = math.sqrt(g[i][i] * g[j][j]) if g[i][i] * g[j][j] > 0 else 0.0
                    cos = g[i][j] / den if den and math.isfinite(den) else math.nan
                    ratio = norms[i] / norms[j] if norms[j] else math.nan
                    rows.append(
                        (iteration, name, names[i], names[j], cos, norms[i], norms[j], ratio,
                         n_params, self.scope if self.scope == "all" else self.module,
                         self.world_size, "rank_local")
                    )  # fmt: skip
                    tb[f"{name}/{names[i]}__{names[j]}/cos"] = cos
                    tb[f"{name}/{names[i]}__{names[j]}/ratio"] = ratio
        if rows and self.writes:
            stamp = seed_stamp()
            gci.append_csv_rows(
                self.path, (*FIELDS, *stamp), [(*r, *stamp.values()) for r in rows]
            )
        if tb_writer is not None and tb and self.writes:
            tb_writer.scalars(tb, iteration, "train/grad_conflict")
