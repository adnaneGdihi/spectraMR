"""Plans of scan settings that do not look at the patient: what one plays on the free-settings
environment, a random one, and the one with the lowest expected Cramer-Rao bound of log T1, T2,
PD and ADC over a tissue sample of training patients. SIMULATED data.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from spectramr.data.plane.datasets._scanner_twin_targets import map_targets, pooled
from spectramr.infrastructure.physics.signal_models.contrast_formulas import CONTRAST_FORMULAS

from .scan_limits import scan_seconds
from .scan_settings import PARAMS, setting

__all__ = ["DESIGN_SIGNALS", "Plan", "fisher_design", "random_plan", "require_designable"]

#: ``((family, fractions), ...)``: a scan per step, its settings as fractions of the box.
Plan = tuple[tuple[int, tuple[float, ...]], ...]

_Signal = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, dict], torch.Tensor]


def _spoiled_gradient_echo(
    t1: torch.Tensor, t2: torch.Tensor, pd: torch.Tensor, v: dict
) -> torch.Tensor:
    """Ernst's signal with T2 for T2*: the simulated tissue has no other transverse decay."""
    e1 = torch.exp(-v["tr_ms"] / t1)
    angle = torch.deg2rad(torch.tensor(float(v["flip_deg"]), dtype=t1.dtype))
    steady = angle.sin() * (1 - e1) / (1 - angle.cos() * e1)
    return pd * steady * torch.exp(-v["te_ms"] / t2)


#: Family to ``(t1, t2, pd, settings) -> signal`` without diffusion weighting.
DESIGN_SIGNALS: dict[str, _Signal] = {
    "spin_echo": lambda t1, t2, pd, v: CONTRAST_FORMULAS["spin_echo"](
        t1, t2, pd, v["tr_ms"], v["te_ms"], 0.0
    ),
    "inversion_recovery": lambda t1, t2, pd, v: CONTRAST_FORMULAS["inversion_recovery"](
        t1, t2, pd, v["tr_ms"], v["te_ms"], v["ti_ms"]
    ),
    "gradient_echo": _spoiled_gradient_echo,
    # The blur of the train is left out, as in its contrast formula.
    "fast_spin_echo": lambda t1, t2, pd, v: CONTRAST_FORMULAS["fast_spin_echo"](
        t1, t2, pd, v["tr_ms"], v["te_ms"], t1.new_tensor(v.get("ti_ms", 0.0))
    ),
}


def require_designable(families: list[str]) -> None:
    if without := sorted(set(families) - set(DESIGN_SIGNALS)):
        raise ValueError(
            f"scan_agent.baselines: fisher_design has no signal formula for {without}; it knows "
            f"{sorted(DESIGN_SIGNALS)}. Leave it out, or best_plan in its place"
        )


def _log_jacobian(family: str, values: dict, theta: torch.Tensor) -> torch.Tensor:
    """``[V, 4]``: d signal / d log (T1, T2, PD, ADC) of ``theta [V, 4]``."""
    t1, t2, pd, adc = theta.unbind(1)
    signal = DESIGN_SIGNALS[family]
    decay = torch.exp(-values.get("b_value", 0.0) * adc)
    at = signal(t1, t2, pd, values) * decay
    step = 1e-5
    d_t1 = (signal(t1 * (1 + step), t2, pd, values) * decay - at) / step
    d_t2 = (signal(t1, t2 * (1 + step), pd, values) * decay - at) / step
    return torch.stack([d_t1, d_t2, at, -values.get("b_value", 0.0) * adc * at], dim=1)


class _Player:
    """The arithmetic of an episode on one scanner: which scans of a plan are played, and for how
    long, exactly as :class:`SettingsEnvironment` would."""

    def __init__(self, env: Any, preset: str) -> None:
        self.env, self.preset = env, preset
        menu = env.menu
        row = menu.localiser
        self.family = menu.rows[menu.names[row]].scan.family
        self.localiser = menu.rows[menu.names[row]].scan
        self.lines = len(menu.lines[preset, row])
        self.used = menu.seconds[preset, row]

    def play(self, plan: Plan, fill: torch.Generator | None = None) -> tuple[Plan, list[tuple]]:
        """``(plan played, [(family, values, lines)])``; scans that do not fit are dropped, and
        with ``fill`` random ones are added until none fits."""
        env = self.env
        used, slots, played, kept = self.used, {("row",)}, [], []
        takes = int(self.family in env.families)
        queue = list(plan)
        while takes < env.max_scans and len(slots) < env.n_slots:
            left = env.menu.limits.budget_s - used
            if queue:
                f, fractions = queue.pop(0)
            elif fill is None:
                break
            else:
                open_ = [
                    i for i, name in enumerate(env.families)
                    if env.values(name, self.preset, [0.0] * env.params, left) is not None
                ]  # fmt: skip
                if not open_:
                    break
                f = open_[int(torch.randint(len(open_), (), generator=fill))]
                fractions = tuple(torch.rand(env.params, generator=fill).tolist())
            name = env.families[f]
            if (values := env.values(name, self.preset, list(fractions), left)) is None:
                continue
            protocol = env.ranges[name].protocol(name, values)
            lines = len(env.offers.variant(self.preset, name, values).lines)
            used += scan_seconds(protocol, lines)
            slots.add((name, *sorted(values.items())))
            takes += 1
            kept.append((f, fractions))
            played.append((name, values, lines))
        return tuple(kept), played


def random_plan(env: Any, preset: str, generator: torch.Generator) -> Plan:
    """Uniform family and settings until nothing fits, as the ``random`` baseline draws."""
    return _Player(env, preset).play((), generator)[0]


def _tissue(env: Any, preset: str, patients: list, boost: float, voxels: int,
            generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """``(theta [V, 4], weight [V])`` of voxels of ``patients``, weighted as the score is."""
    thetas, weights = [], []
    for patient in patients:
        maps = env._scene(patient, preset)[0]
        shading = env._scan(patient, preset, env.menu.localiser, 0).shading
        truth = map_targets(maps, maps.pd.new_tensor(1.0), shading)
        inside = truth["map_mask"].flatten() > 0
        theta = torch.stack([truth[k].flatten() for k in ("t1_ms", "t2_ms", "pd", "adc")], dim=1)
        weights.append((1.0 + boost * pooled(maps, maps.lesion).flatten())[inside])
        thetas.append(theta[inside])
    # The design is arithmetic on a few hundred voxels, done on the host once.
    theta, weight = torch.cat(thetas).double().cpu(), torch.cat(weights).double().cpu()
    pick = torch.randperm(len(theta), generator=generator)[:voxels]
    return theta[pick].clamp_min(1e-6), weight[pick]


def _noise(env: Any, preset: str, patient: tuple) -> dict[tuple, float]:
    """Noise per k-space sample of one average of each family, and of each combination of the values
    it offers, on the targets' grid, where a scan of ``m`` samples is scaled by ``n / m``; from one
    simulated scan each."""
    maps, condition = env._scene(patient, preset)
    left = env.menu.limits.budget_s
    out = {}
    limits = env.menu.limits
    fixed = (left, env.menu.scanner.field_t(preset), limits.sar_max, limits.pulse_ms)
    for family in env.families:
        for one in env.offers.variants[preset, family]:
            values = setting(one.box, [0.0] * len(PARAMS), *fixed)
            if values is None:
                continue
            name = env._write(family, {**values, **one.chosen})
            scan = env.menu.scanner.acquire(
                env.menu.anatomy, name, env.sliced(maps, name), condition, one.lines, 0
            )
            on_grid = env.menu.config.matrix / one.matrix
            out[family, one.key] = float(scan.noise_std) * on_grid * values["averages"] ** 0.5
        if all(name != family for name, _ in out):
            raise ValueError(f"scan_agent: no {family} scan fits the budget")
    return out


def fisher_design(
    env: Any,
    preset: str,
    patients: list,
    lesion_boost: float,
    generator: torch.Generator,
    *,
    voxels: int = 512,
    trials: int = 2000,
) -> tuple[Plan, float]:
    """``(plan, criterion)`` of the lowest weighted mean of the summed standard-deviation bounds:
    the best of ``trials`` random plans, then ``trials`` single-scan changes of it."""
    theta, weight = _tissue(env, preset, patients, lesion_boost, voxels, generator)
    sigma = _noise(env, preset, patients[0])
    precision = torch.diag(1.0 / theta.log().var(0).clamp_min(1e-4))
    n = env.menu.config.matrix
    player = _Player(env, preset)
    row = player.localiser
    base = {"tr_ms": row.tr_ms, "te_ms": row.te_ms, "ti_ms": row.ti_ms or 0.0,
            "flip_deg": row.flip_deg or 90.0, "b_value": row.b_value or 0.0,
            "averages": row.averages}  # fmt: skip
    first = (player.family, base, player.lines, row.matrix or n)
    start_noise = sigma.get((player.family, ()))
    if start_noise is None:  # its family offers lists of values, or is not offered
        own = float(env._scan(patients[0], preset, env.menu.localiser, 0).noise_std)
        start_noise = own * n / (row.matrix or n) * row.averages**0.5

    def information(
        family: str, values: dict, lines: int, matrix: int, noise: float
    ) -> torch.Tensor:
        jacobian = _log_jacobian(family, values, theta)
        fraction = lines * matrix / n**2
        scale = values["averages"] * fraction / noise**2
        return scale * jacobian[:, :, None] * jacobian[:, None, :]

    start = precision + information(*first, start_noise)

    def criterion(played: list[tuple]) -> float:
        total = start.clone()
        for family, values, lines in played:
            one = env.offers.variant(preset, family, values)
            total += information(family, values, lines, one.matrix, sigma[family, one.key])
        bound = torch.linalg.inv(total).diagonal(dim1=1, dim2=2).clamp_min(0).sqrt().sum(1)
        return float((bound * weight).sum() / weight.sum())

    best: tuple[float, Plan] = (float("inf"), ())
    for _ in range(trials):
        plan, played = player.play((), generator)
        best = min(best, (criterion(played), plan))
    for _ in range(trials):
        changed = list(best[1])
        if not changed:
            break
        at = int(torch.randint(len(changed), (), generator=generator))
        move = int(torch.randint(3, (), generator=generator))
        if move == 0:  # nudge one scan's settings
            f, fractions = changed[at]
            nudged = torch.tensor(fractions) + 0.15 * torch.randn(
                len(fractions), generator=generator
            )
            changed[at] = (f, tuple(nudged.clamp(0.0, 1.0).tolist()))
        elif move == 1:  # drop it: the rest moves up and random scans fill the end
            del changed[at]
        else:  # another family at the same fractions
            f = int(torch.randint(len(env.families), (), generator=generator))
            changed[at] = (f, changed[at][1])
        plan, played = player.play(tuple(changed), generator)
        best = min(best, (criterion(played), plan))
    return best[1], best[0]
