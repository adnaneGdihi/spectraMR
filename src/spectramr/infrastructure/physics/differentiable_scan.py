"""The k-space of a Cartesian scan of one slice as a differentiable function of the patient, the scanner,
the settings and the faults.

The model of the simulator's closed form (``spectramr_io.scanner_at_rest``) and, for a patient that moves
between the readouts, of its ``play``: every cell of the object grid rings with its own decay and
off-resonance, seen by the coils where the cell lies when its line is read::

    s_c(l, n) = sum_r  coil_c(r_l) A_l(r) exp(-t_n / T2)
                       exp(-2 pi i [f(r_l) d_n + kx_n x_l + ky_l y_l])

Not in it: T2', eddy currents, slice profile, concomitant fields, flow. The simulator's ``play`` has them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

import torch
from spectramr_io.scanner_closed_echo import is_echo_train, read_echo_train, steady_train
from spectramr_io.scanner_fields import positions
from spectramr_io.scanner_sequence import (
    MAX_TRANSIENT,
    read_cartesian,
    steady_mz,
)

__all__ = ["Faults", "NotPlayableError", "Readouts", "Slice", "refuse_unplayed", "scan_kspace"]

_TURN = -2.0 * math.pi
_MM, _MS, _US = 1e-3, 1e-3, 1e-6


class NotPlayableError(ValueError):
    """The settings, or the object with them, are not a scan this model plays."""


@dataclass(frozen=True)
class Readouts:
    """What a sequence plays: ``kx``, ``t`` (since the excitation, in a train since the echo) and ``dephasing`` of the ``N`` samples,
    ``ky``, ``phase`` (rad), ``start`` (s) and ``echo`` of the ``L`` lines. ``timing`` holds what sets the
    amplitude, as numbers or 0-d tensors (s, degrees); ``span`` is the start of the first and of the last line
    of the whole scan; ``b`` is in s/mm^2."""

    kx: torch.Tensor
    t: torch.Tensor
    dephasing: torch.Tensor
    ky: torch.Tensor
    phase: torch.Tensor
    start: torch.Tensor
    echo: torch.Tensor
    timing: Mapping[str, Any]
    span: tuple[float, float]
    b: float = 0.0

    @classmethod
    def of(cls, seq: Any, field_t: float, voxel_mm: float, device: Any = None) -> Readouts:
        """Those of a sequence of the simulator: a spin or spoiled gradient echo, or an echo train."""
        train = is_echo_train(seq)
        a = (read_echo_train if train else read_cartesian)(seq, field_t, voxel_mm)

        def on(value: Any) -> torch.Tensor:
            return torch.as_tensor(value, dtype=torch.float32, device=device)

        names = (
            "tr",
            "flip",
            "refocus",
            "first",
            *(("esp", "ti", "inversion", "restore") if train else ("tau", "spin_echo")),
        )
        if a["kz"].max() - a["kz"].min() > 1e-3:
            raise ValueError("a sequence with encoding along z is a volume, not a slice")
        start = a["excitations"] * float(a["tr"])
        still = torch.zeros(len(a["ky"]), dtype=torch.long, device=device)
        return cls(
            kx=on(a["kx"]), t=on(a["t"]), dephasing=on(a["dephasing"]), ky=on(a["ky"]),
            phase=on(a["phase"]), start=on(start),
            echo=torch.as_tensor(a["echo"], device=device).long() if train else still,
            timing={"train": train, **{n: a[n] for n in names}},
            span=(float(start.min()), float(start.max())), b=float(a["b"]),
        )  # fmt: skip

    def with_settings(self, **settings: torch.Tensor) -> Readouts:
        """The same lines at another ``tr`` (s), ``te`` (s, not of a train), ``ti`` (s) or ``flip`` (degrees)."""
        timing, out = dict(self.timing), {}
        if (te := settings.pop("te", None)) is not None:
            if timing["train"]:
                raise ValueError("the echo time of a train follows from its order of lines")
            if timing["spin_echo"]:
                out["t"] = self.t + te - 2.0 * timing["tau"]
                timing["tau"] = te / 2.0
            else:
                shift = te - self.echo_time
                out["t"], out["dephasing"] = self.t + shift, self.dephasing + shift
        if unknown := set(settings) - set(timing):
            raise ValueError(f"this sequence has no settings {sorted(unknown)}")
        return replace(self, timing=timing | settings, **out)

    def part(self, lines: torch.Tensor, samples: torch.Tensor | None = None) -> Readouts:
        """Only the lines ``lines``, and of each only ``samples``."""
        picks = {"ky": lines, "phase": lines, "start": lines, "echo": lines}
        if samples is not None:
            picks |= {"kx": samples, "t": samples, "dephasing": samples}
        return replace(self, **{name: getattr(self, name)[which] for name, which in picks.items()})

    def to(self, device: Any) -> Readouts:
        held = {f.name: getattr(self, f.name) for f in fields(self)}
        return replace(
            self, **{k: v.to(device) for k, v in held.items() if isinstance(v, torch.Tensor)}
        )

    @property
    def echo_time(self) -> torch.Tensor:
        """Of a spin or gradient echo: the time of the sample nearest the centre of k-space."""
        return self.t[self.kx.abs().argmin()]


@dataclass(frozen=True)
class Slice:
    """The patient and the scanner's fields on one grid ``[H, W]`` over ``fov_mm`` ``(y, x)``: T1 and T2
    (ms), proton density, real or complex, optionally ADC (mm^2/s) and
    chemical shift ``shift_hz``; off-resonance ``b0_hz``, relative transmit field ``b1`` and the coils
    ``[C, H, W]``. The patient moves, the fields stay."""

    t1_ms: torch.Tensor
    t2_ms: torch.Tensor
    pd: torch.Tensor
    b0_hz: torch.Tensor
    b1: torch.Tensor
    coils: torch.Tensor
    fov_mm: tuple[float, float]
    field_t: float
    adc: torch.Tensor | None = None
    shift_hz: torch.Tensor | None = None


@dataclass(frozen=True)
class Faults:
    """What a scan did other than its sequence says. ``delay_us``: of the readout gradient;
    ``gradient_scale`` ``[2]``: relative error of x and y; ``drift_hz`` ``[L]``: of each line; ``poses``
    ``[S, 3]``: x, y (mm) and turn (degrees) of the patient, and ``groups`` the lines read in each pose."""

    delay_us: torch.Tensor | None = None
    gradient_scale: torch.Tensor | None = None
    drift_hz: torch.Tensor | None = None
    poses: torch.Tensor | None = None
    groups: tuple[torch.Tensor, ...] = ()


def _phasor(turns: torch.Tensor) -> torch.Tensor:
    angle = _TURN * (turns - turns.detach().round())
    return torch.complex(torch.cos(angle), torch.sin(angle))


def _steady(
    one: Slice, at: torch.Tensor, b1: torch.Tensor, reads: Readouts
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(echoes [E, cells], Mz before the excitation, its gain per repetition)``: per unit density, without
    the decay in the readout."""
    a = dict(reads.timing)
    t1, t2 = (value.flatten()[at] * _MS for value in (one.t1_ms, one.t2_ms))
    if a["train"]:
        return steady_train(a, t1, t2, b1)[:3]
    radians = math.pi / 180.0
    angle = a["flip"] * radians * b1
    turn = torch.cos(a["refocus"] * radians * b1) if a["spin_echo"] else None
    mz, gain = steady_mz(a, t1, angle, turn)
    echo = mz * torch.sin(angle)
    if turn is not None:
        echo = echo * 0.5 * (1.0 - turn)
    return echo[None], mz, gain


def _amplitude(one: Slice, at: torch.Tensor, b1: torch.Tensor, reads: Readouts) -> torch.Tensor:
    echoes = _steady(one, at, b1, reads)[0]
    if one.adc is not None and reads.b > 0:
        echoes = echoes * torch.exp(-reads.b * one.adc.flatten()[at])
    return echoes * one.pd.flatten()[at]


def refuse_unplayed(one: Slice, reads: Readouts, cells: torch.Tensor) -> None:
    """Raises where the steady state is not what was scanned: tissue without T1 or T2, or a first line so
    early that the magnetisation had not settled."""
    if ((one.t1_ms.flatten()[cells] <= 0) | (one.t2_ms.flatten()[cells] <= 0)).any():
        raise NotPlayableError("a cell has a density but no T1 or T2")
    _, mz, gain = _steady(one, cells, one.b1.flatten()[cells], reads)
    away = (1.0 - mz).abs() * gain.abs() ** reads.timing["first"] / mz.abs().clamp_min(1e-12)
    if not (off := float(away.max())) <= MAX_TRANSIENT:
        raise NotPlayableError(
            f"the first line is {off:.1e} from the steady state (at most {MAX_TRANSIENT:.0e}): the "
            "sequence needs more repetitions before it reads"
        )


def _moved(
    pose: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Where cells at ``x, y`` (m) lie after a turn about the isocentre and a shift."""
    turn = torch.deg2rad(pose[2])
    c, s = torch.cos(turn), torch.sin(turn)
    return c * x - s * y + pose[0] * _MM, s * x + c * y + pose[1] * _MM


def _field_at(
    maps: torch.Tensor, x: torch.Tensor, y: torch.Tensor, edge: tuple[torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    """``maps`` ``[K, H, W]`` between the cells whose positions run over ``edge`` ``(y, x)``, the nearest edge
    beyond them. Written out because ``grid_sample`` has no forward derivative."""
    w = maps.shape[2]
    corner, share = [], []
    for at, of in ((y, edge[0]), (x, edge[1])):
        place = ((at - of[0]) / (of[1] - of[0])).clamp(0.0, len(of) - 1.0)
        low = place.detach().floor().clamp(max=len(of) - 2.0)
        corner.append(low.long())
        share.append(place - low)
    first, flat = corner[0] * w + corner[1], maps.flatten(1)
    (v, u) = share
    top = flat[:, first] * (1.0 - u) + flat[:, first + 1] * u
    below = flat[:, first + w] * (1.0 - u) + flat[:, first + w + 1] * u
    return top * (1.0 - v) + below * v


def scan_kspace(
    one: Slice,
    reads: Readouts,
    faults: Faults | None = None,
    *,
    matrix: tuple[int, int],
    cells: torch.Tensor | None = None,
) -> torch.Tensor:
    """``[C, L, N]`` noise-free samples, in the scale of the simulator's scans.

    ``matrix`` ``(ny, nx)`` is the image the lines are for. ``cells`` ``[M]`` indexes the cells of the
    flattened grid that hold the object (``pd.flatten().nonzero()``); the others are skipped, and without
    it every cell is summed. Finding it waits for the GPU, so a fit does it once.
    """
    faults = Faults() if faults is None else faults
    h, w = one.pd.shape
    at = torch.arange(h * w, device=one.pd.device) if cells is None else cells
    where = positions((h, w), matrix, one.fov_mm, device=one.pd.device).to(one.t1_ms) * _MM
    x_of, y_of = where[0, 0], where[1, :, 0]
    x, y = x_of[at % w], y_of[at // w]
    kx, ky = reads.kx, reads.ky
    if faults.gradient_scale is not None:
        kx, ky = kx * (1.0 + faults.gradient_scale[0]), ky * (1.0 + faults.gradient_scale[1])
    if faults.delay_us is not None:
        # The samples see the gradient as it was a delay earlier; the prephaser is over by then.
        kx = kx - (reads.kx[-1] - reads.kx[0]) / (reads.t[-1] - reads.t[0]) * faults.delay_us * _US
    decay = reads.t[None] / (one.t2_ms.flatten()[at, None] * _MS)
    decay = torch.exp(-decay)
    shift = 0.0 if one.shift_hz is None else one.shift_hz.flatten()[at]
    seen = torch.cat([torch.stack([one.b0_hz, one.b1]), one.coils.real, one.coils.imag])

    def lines(pose: torch.Tensor | None, which: torch.Tensor | slice) -> torch.Tensor:
        if pose is None:
            px, py, found = x, y, seen.flatten(1)[:, at]
        else:
            px, py = _moved(pose, x, y)
            found = _field_at(seen, px, py, (y_of, x_of))
        f, b1 = found[0] + shift, found[1]
        coils = torch.complex(*found[2:].chunk(2))
        amplitude = _amplitude(one, at, b1, reads)[reads.echo[which]]
        time = decay * _phasor(f[:, None] * reads.dephasing + px[:, None] * kx)
        along = amplitude * _phasor(ky[which, None] * py)  # [l, cells]
        return ((coils[:, None] * along).flatten(0, 1) @ time).unflatten(0, (len(coils), -1))

    if faults.poses is None:
        out = lines(None, slice(None))
    else:
        groups = faults.groups
        if len(groups) != len(faults.poses):
            raise ValueError(f"{len(faults.poses)} poses for {len(groups)} groups of lines")
        parts = [lines(p, g) for p, g in zip(faults.poses, groups, strict=True)]
        out = torch.cat(parts, dim=1)[:, torch.argsort(torch.cat(groups))]
    angle = reads.phase[:, None]
    if faults.drift_hz is not None:
        angle = angle + _TURN * faults.drift_hz[:, None] * reads.dephasing
    scale = 1.0 / ((w // matrix[1]) ** 2 * math.sqrt(matrix[0] * matrix[1]))
    return out * torch.complex(torch.cos(angle), torch.sin(angle)) * scale
