"""Line saliency through a cold-diffusion k-space sampler at one cascade rung.

The cold strategy builds its rung measurement and mask itself
(``_cold_rung_input_and_mask``), so the probe goes in there: the strategy reads
``_line_saliency_perturb`` right after building them and lets it swap in the perturbed
copies. Everything else is the strategy's own reconstruction, ``_generate_validation_prediction``,
the call the scored cascade makes (no second sampler is built), with the unperturbed loader
input expanded over the copies, and its coil maps are estimated once from that input.
The add-one reference is that input: the repetition the rung mask was cut from.

Cost per slice: about ``(1 + ceil(L / chunk))`` reconstructions, each a full reverse loop of
NFE model calls (``NFE`` the rung's reverse steps), ``L`` the probed lines; once per run two
more single-copy reconstructions and one two-copy reconstruction check the determinism.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch

from spectramr.core.device_backend import oom_exceptions
from spectramr.infrastructure.training.kspace_line_saliency_admission import batch_refusal
from spectramr.infrastructure.training.kspace_line_saliency_cold_scoring import cold_scoring_views
from spectramr.infrastructure.training.kspace_line_saliency_probe import probe_slice
from spectramr.infrastructure.training.kspace_line_saliency_recorder import (
    ID_COLUMNS,
    KSpaceLineSaliencyRecorder,
    batch_view,
    id_cell,
)
from spectramr.infrastructure.training.validation_rows import identifier_strings

__all__ = ["PERTURB_ATTR", "SamplerLineSaliencyRecorder"]

#: The strategy attribute ``_generate_validation_prediction`` reads after building the rung.
PERTURB_ATTR = "_line_saliency_perturb"
#: What one reconstruction writes on the strategy for the scoring that follows it.
_STASH = (
    "_zf_measurement",
    "_rung_mask",
    "_rung_acquired",
    "_rung_measured_maps",
    "_rung_gain_proposals",
    "_rung_guide_proposals",
    "_rung_input_fingerprint",
    "_ensemble_members",
    "_residual_rung",
    "_calibration_rung",
    "_current_smaps",
)

#: Instance attributes the probe sets for its own reconstructions and removes after.
_OVERRIDES = (PERTURB_ATTR, "_smaps_from_measured_input")

Perturb = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


@contextmanager
def _kept(strategy: Any) -> Iterator[None]:
    """Restore every stash the probe reconstructions overwrite; drop what it added."""
    absent = object()
    saved = {name: vars(strategy).get(name, absent) for name in (*_STASH, *_OVERRIDES)}
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is absent:
                vars(strategy).pop(name, None)
            else:
                setattr(strategy, name, value)


class SamplerLineSaliencyRecorder(KSpaceLineSaliencyRecorder):
    """Probes the rung ``cascade_rung`` of each test slice; called after the cascade."""

    def __init__(self, *, cascade_rung: float, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.cascade_rung = float(cascade_rung)
        self.timestep: int | None = None

    def _rung_timestep(self, strategy: Any) -> int | None:
        from spectramr.models.diffusion.cold_rung import RungStatus, rung_for_acceleration

        mask_gen = getattr(strategy, "mask_generator", None)
        accelerator = mask_gen._get_accelerator(None) if mask_gen is not None else None
        if accelerator is None or not hasattr(accelerator, "timestep_for_acceleration"):
            return None
        try:
            rung = rung_for_acceleration(
                accelerator, self.cascade_rung, int(strategy.num_timesteps)
            )
        except ValueError:
            return None
        return int(rung.timestep) if rung.status is RungStatus.OK else None

    def observe_sampler(
        self,
        strategy: Any,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_data: Any,
        scale: Any,
    ) -> None:
        """Probe the slices of this validated batch until ``max_slices`` are done."""
        self.guarded(self._observe_sampler, strategy, input_batch, target_batch, batch_data, scale)

    def _observe_sampler(
        self,
        strategy: Any,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_data: Any,
        scale: Any,
    ) -> None:
        if self.timestep is None:
            self.timestep = self._rung_timestep(strategy)
            self.refusal = batch_refusal(rung_usable=self.timestep is not None)
            if self.refusal is not None:
                return
        n = int(input_batch.shape[0])
        ids = identifier_strings(batch_data, n)
        with torch.no_grad(), _kept(strategy):
            for b in range(n):
                if self.done:
                    return
                per_slice = torch.is_tensor(scale) and scale.dim() > 0 and scale.shape[0] == n
                scale_b = scale[b : b + 1] if per_slice else scale
                cells = {k: id_cell(ids.get(k, ""), b) for k in ID_COLUMNS}
                self._sampler_slice(
                    strategy,
                    input_batch[b : b + 1],
                    target_batch[b : b + 1],
                    batch_data,
                    scale_b,
                    b,
                    n,
                    cells,
                )

    def _reconstruct(
        self,
        strategy: Any,
        y: torch.Tensor,
        target: torch.Tensor,
        batch_data: Any,
        scale: Any,
        b: int,
        n: int,
        k: int,
        perturb: Perturb,
    ) -> torch.Tensor:
        """Per-copy nrmse of ``k`` reconstructions whose rung inputs ``perturb`` rewrites."""
        from spectramr.core.metrics.registry import get_metric
        from spectramr.models.interfaces.bottleneck import held_out_scoring

        view = batch_view(batch_data, b, n, k)
        stamp = torch.full((k,), self.timestep, dtype=torch.long, device=y.device)
        vars(strategy)[PERTURB_ATTR] = perturb
        try:
            # held_out_scoring: a probe copy never becomes an embedding row.
            with held_out_scoring():
                pred = strategy._generate_validation_prediction(
                    y.expand(k, *y.shape[1:]).contiguous(),
                    target.expand(k, *target.shape[1:]),
                    stamp,
                    view,
                    {"batch_idx": 1},
                    start_timestep=self.timestep,
                    with_second_repetition=False,
                    accel=None,
                )
            target_k = target.expand(k, *target.shape[1:])
            one = torch.is_tensor(scale) and scale.dim() > 0 and scale.shape[0] == 1
            scale_k = scale.expand(k, *scale.shape[1:]) if one else scale
            views = cold_scoring_views(strategy, pred, target_k, view, scale_k)
        finally:
            vars(strategy).pop(PERTURB_ATTR, None)
        metric = get_metric("nrmse", device=views.pred.device)
        return torch.vmap(metric.compute_metric)(views.pred, views.target)

    def _sampler_slice(
        self,
        strategy: Any,
        y: torch.Tensor,
        target: torch.Tensor,
        batch_data: Any,
        scale: Any,
        b: int,
        n: int,
        cells: dict[str, str],
    ) -> None:
        rung: dict[str, torch.Tensor] = {}
        # Coil maps are estimated once, from the unperturbed input, and held for every copy;
        # per copy they would cost an estimate per row (the memo keys on the tensor).
        estimate, maps = strategy._smaps_from_measured_input, {}

        def fixed_maps(inp: torch.Tensor | None) -> torch.Tensor | None:
            if "m" not in maps:
                maps["m"] = estimate(y)
            m = maps["m"]
            return None if m is None else m.expand(inp.shape[0], *m.shape[1:])

        vars(strategy)["_smaps_from_measured_input"] = fixed_maps

        def capture(masked: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            rung["y"], rung["mask"] = masked[:1], mask[:1]
            return masked, mask

        def run(k: int, perturb: Perturb) -> torch.Tensor:
            return self._reconstruct(strategy, y, target, batch_data, scale, b, n, k, perturb)

        baseline = run(1, capture).reshape(-1)[0]
        self.forwards += 1
        measured, mask = rung["y"], rung["mask"].to(torch.float32)

        def forward(copies: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
            k = int(copies.shape[0])
            try:
                return run(k, lambda _y, m: (copies, masks.to(m.dtype)))
            except oom_exceptions(copies.device):
                raise
            except (ValueError, RuntimeError) as exc:
                # One copy the sampler refuses (an envelope fit, a guard) fails its chunk;
                # each copy reruns alone, and a refused one becomes a NaN (a skipped row).
                self.notes.append(f"sampler refused a probe copy: {str(exc).splitlines()[0]}")
                return torch.stack([one(copies[i : i + 1], masks[i : i + 1]) for i in range(k)])

        def one(copy: torch.Tensor, m1: torch.Tensor) -> torch.Tensor:
            self.forwards += 1
            try:
                return run(1, lambda _y, m: (copy, m1.to(m.dtype))).reshape(())
            except oom_exceptions(copy.device):
                raise
            except (ValueError, RuntimeError):
                return torch.full((), float("nan"), device=copy.device)

        if not self._checked:
            # The same reconstruction again, and two unperturbed copies in one batch: a
            # sampler drawing batch-shaped noise gives a copy other noise than the baseline.
            again = run(1, capture).reshape(-1)[0]
            pair = forward(measured.expand(2, *measured.shape[1:]), mask.expand(2, *mask.shape[1:]))
            self.forwards += 2
            self._checked = True
            same = torch.allclose(
                torch.stack([again, *pair]), baseline.expand(3), rtol=1e-4, atol=1e-7
            )
            self.refusal = batch_refusal(deterministic=bool(same))
            if self.refusal is not None:
                return
        probe = probe_slice(
            forward,
            measurement=measured,
            reference=y,
            mask=mask,
            pe_dim=self.pe_dim,
            stride=self.line_stride,
            chunk=self.chunk,
            cells=cells,
            index=len(self.slices),
            baseline=baseline,
        )
        self.forwards += probe.forwards
        self.refusal = probe.refusal
        if probe.summary is not None:
            probe.summary["cascade_rung"] = self.cascade_rung
            probe.summary["timestep"] = self.timestep
            self.rows += probe.rows
            self.slices.append(probe.summary)
