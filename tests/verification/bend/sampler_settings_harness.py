"""Cases, the Python observation and the Bend call for the generator-to-sampler hand-over.

A case is the sampler name, what the generator holds for each setting (``Absent``,
``Default`` or ``Other`` for the eleven settings its constructor assigns, ``clip_reference``
among them (the one whose absence takes a default instead of refusing); ``Dflt`` or ``Alt`` for a resolved reverse-physics or run-geometry field),
whether ``kspace_log_scaled`` was supplied, and what the DC noise source provides. The production ``_sampler_kwargs`` and
``_dc_noise_kwargs`` run bound to a stub carrying those attributes; every value the
dict holds is read back by value and classified against the setting's two values.
"""

from __future__ import annotations

import inspect
import random
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch

from spectramr.infrastructure.physics.data_consistency import NoiseAdaptiveDataConsistency
from spectramr.infrastructure.physics.whitened_guard_dc import WhitenedGuardDataConsistency
from spectramr.models.diffusion.cold_mri_sampler import ColdMRISampler
from spectramr.models.diffusion.reverse_physics import ReversePhysics
from spectramr.models.diffusion.samplers.registry import list_available
from spectramr.models.generators.kspace_cold_diffusion import probe, sampler_kwargs

BATCH = 2
#: Not modelled: its hand-on and default belong to construct/clip_reference_default.
UNMODELLED = frozenset({"clip_reference"})
_PHYSICS = ReversePhysics()

#: (Gen field, kwarg, Key constructor, kind, attribute, Dflt value, Alt value). Kind ``S`` is
#: read through ``getattr(self, attr, <inline default>)``, ``D`` is a direct read.
_SIG = inspect.signature(ColdMRISampler.__init__).parameters


def _sig(name: str) -> Any:
    return _SIG[name].default


FIELDS: list[tuple[str, str, str, str, str, Any, Any]] = [
    ("m", "model", "KModel", "D", "", "self", "self"),
    ("nt", "num_timesteps", "KNumTimesteps", "D", "num_timesteps", 100, 50),
    ("ma", "max_acceleration", "KMaxAcceleration", "D", "kspace_process.max_accel", 8.0, 4.0),
    ("cf", "center_fraction", "KCenterFraction", "D", "kspace_process.center_fraction", 0.08, 0.04),
    ("dm", "dc_method", "KDcMethod", "S", "_dc_method", _sig("dc_method"), "soft"),
    ("dw", "dc_weight", "KDcWeight", "S", "_dc_weight", _sig("dc_weight"), 0.5),
    ("st", "sampling_steps", "KSamplingSteps", "D", "", None, 10),
    ("mo", "reverse_mode", "KReverseMode", "S", "_reverse_mode", _sig("reverse_mode"), "replace_freeze"),
    ("cr", "reverse_clip_ratio", "KReverseClipRatio", "S", "_reverse_clip_ratio",
     _sig("reverse_clip_ratio"), 1.3),
    ("ss", "sampler_sigma", "KSamplerSigma", "S", "_sampler_sigma", _sig("sampler_sigma"), 0.25),
    ("sd", "sampler_seed", "KSamplerSeed", "S", "_sampler_seed", _sig("sampler_seed"), 7),
    ("sr", "selection_rule", "KSelectionRule", "S", "_selection_rule",
     _sig("selection_rule"), "other_rule"),
    ("ra", "refine_alpha", "KRefineAlpha", "S", "_refine_alpha", _sig("refine_alpha"), 0.5),
    ("fz", "freeze_from_acceleration", "KFreezeFromAcceleration", "S",
     "_freeze_from_acceleration", _sig("freeze_from_acceleration"), 6.0),
    ("ic", "integrity_check", "KIntegrityCheck", "S", "_integrity_check",
     _sig("integrity_check"), "raise"),
    ("de", "decay_envelope", "KDecayEnvelope", "D", "decay_envelope", _PHYSICS.decay_envelope, "per_sample"),
    ("pr", "projection", "KProjection", "D", "projection", _PHYSICS.projection, "spirit"),
    ("tr", "dc_trust", "KDcTrust", "D", "dc_trust", _PHYSICS.dc_trust, "fitted_decay"),
    ("sp", "support_radius", "KSupportRadius", "D", "support_radius", _PHYSICS.support_radius, 3),
    ("rd", "reverse_dc", "KReverseDc", "D", "reverse_dc", _PHYSICS.reverse_dc, "unconstrained"),
    ("oi", "observed_input", "KObservedInput", "D", "observed_input",
     _PHYSICS.observed_input, "measurement"),
    ("no", "noise_order", "KNoiseOrder", "D", "noise_order", _PHYSICS.noise_order, "after_bound"),
]  # fmt: skip
#: ``clip_reference`` is handed on with its owner's default; its value is not modelled (see UNMODELLED).
CLIP = ("cl", "_clip_reference")
SLOTS = [f[0] for f in FIELDS if f[3] == "S"]
ASSIGNED = [*SLOTS, CLIP[0]]  # the ten settings whose absence refuses, and clip_reference
VALS = [f[0] for f in FIELDS if f[3] == "D"]
KWARGS = [f[1] for f in FIELDS] + ["kspace_log_scaled", "measurement_noise_sigma"]
BASE_KWARGS = {"model", "num_timesteps", "max_acceleration", "center_fraction", "dc_method",
               "dc_weight", "sampling_steps"}  # fmt: skip
SLOT_STATES = ("Absent", "Default", "Other")
VAL_STATES = ("Dflt", "Alt")
LS_STATES = ("Unset", "Dflt", "Alt")
NOISE_STATES = ("NoNoise", "HasD", "HasA", "Refused")
LOG_SCALED = {"Dflt": False, "Alt": True}
SIGMA = {"HasD": torch.zeros(BATCH), "HasA": torch.full((BATCH,), 0.5)}
OTHERS = [n for n in list_available() if n != "cold_mri"] + ["not_a_registered_sampler"]

Case = tuple[str, dict[str, str], str, str, int]  # sampler, settings, ls, noise, variant


def baseline() -> dict[str, str]:
    return {**{f[0]: "Default" if f[3] == "S" else "Dflt" for f in FIELDS}, CLIP[0]: "Default"}


def case_domain(seed: int = 20261126, random_cases: int = 300) -> list[Case]:
    """One-at-a-time variants of the baseline, for every sampler, then seeded random ones."""
    samplers = ["cold_mri", *OTHERS]
    out: list[Case] = []
    for i, sampler in enumerate(samplers):
        base = baseline()
        out.append((sampler, dict(base), "Dflt", "NoNoise", i))
        for f in ASSIGNED:
            out += [(sampler, {**base, f: s}, "Dflt", "NoNoise", i) for s in ("Absent", "Other")]
        out += [(sampler, {**base, f: "Alt"}, "Dflt", "NoNoise", i) for f in VALS[1:]]
        out += [(sampler, dict(base), ls, "NoNoise", i) for ls in ("Unset", "Alt")]
        out += [(sampler, dict(base), "Dflt", n, i) for n in NOISE_STATES[1:]]
    rng = random.Random(seed)
    for _ in range(random_cases):
        settings = {f[0]: rng.choice(SLOT_STATES if f[3] == "S" else VAL_STATES) for f in FIELDS}
        settings[CLIP[0]] = rng.choice(("Absent", "Default", "Other"))
        settings["m"] = "Dflt"
        out.append(
            (rng.choice(samplers), settings, rng.choice(LS_STATES), rng.choice(NOISE_STATES),
             rng.randrange(8))
        )  # fmt: skip
    return out


def _value(f: tuple, state: str) -> Any:
    return f[6] if state in ("Other", "Alt") else f[5]


def make_stub(settings: dict[str, str], ls: str, noise: str, variant: int, fn: Callable) -> Any:
    """A generator stand-in carrying the attributes the case holds; ``fn`` is ``_sampler_kwargs``."""
    stub = type("Stub", (), {"_sampler_kwargs": fn, "_dc_noise_kwargs": probe._dc_noise_kwargs})()
    stub.kspace_process = SimpleNamespace()
    physics: dict[str, Any] = {}
    if settings[CLIP[0]] != "Absent":
        setattr(stub, CLIP[1], "band_local")
    for f in FIELDS:
        state = settings[f[0]]
        if state == "Absent":
            continue
        value = stub if f[0] == "m" else _value(f, state)
        if f[3] == "S":
            setattr(stub, f[4], value)
        elif f[4].startswith("kspace_process."):
            setattr(stub.kspace_process, f[4].split(".")[1], value)
        elif f[4] in ReversePhysics.__dataclass_fields__:
            physics[f[4]] = value
        elif f[4]:
            setattr(stub, f[4], value)
    stub._reverse_physics = ReversePhysics(**physics)
    stub._kspace_log_scaled = None if ls == "Unset" else LOG_SCALED[ls]
    if noise == "NoNoise":
        stub.dc_noise_sigma_source = ("estimate", "committed")[variant % 2]
        stub.dc_layer = (
            object.__new__(NoiseAdaptiveDataConsistency) if variant % 2 == 0 else object()
        )
    else:
        stub.dc_noise_sigma_source = ("committed", "whitened")[variant % 2]
        layer = (NoiseAdaptiveDataConsistency, WhitenedGuardDataConsistency)[(variant // 2) % 2]
        stub.dc_layer = object.__new__(layer)
    return stub


def _noise_arg(noise: str, variant: int) -> torch.Tensor | None:
    if noise in SIGMA:
        return SIGMA[noise]
    if noise == "Refused":
        return None if variant % 2 == 0 else torch.zeros(BATCH + 1)
    return SIGMA["HasA"]


def _steps(settings: dict[str, str]) -> int | None:
    return FIELDS[6][6] if settings["st"] == "Alt" else FIELDS[6][5]


def _same(got: Any, want: Any) -> bool:
    return got is want or (type(got) is type(want) and bool(got == want))


def _classify(f: tuple, got: Any, stub: Any) -> int:
    if _same(got, stub if f[0] == "m" else f[5]):
        return 1
    return 2 if _same(got, f[6]) else 3


def observe(case: Case, fn: Callable = sampler_kwargs._sampler_kwargs) -> list[int]:
    """What production does: ``[9]`` for a refusal, else one code per kwarg (0 not sent)."""
    sampler, settings, ls, noise, variant = case
    stub = make_stub(settings, ls, noise, variant, fn)
    try:
        got = stub._sampler_kwargs(sampler, _steps(settings), _noise_arg(noise, variant), BATCH)
    except (ValueError, AttributeError, KeyError, TypeError):
        return [9]
    codes: list[int] = []
    for f in FIELDS:
        codes.append(_classify(f, got[f[1]], stub) if f[1] in got else 0)
    codes.append(
        _classify(("", "", "", "", "", False, True), got["kspace_log_scaled"], stub)
        if "kspace_log_scaled" in got
        else 0
    )
    nz = got.get("measurement_noise_sigma")
    codes.append(
        0
        if nz is None
        else 1
        if torch.equal(nz, SIGMA["HasD"])
        else 2
        if torch.equal(nz, SIGMA["HasA"])
        else 3
    )
    if set(got) - set(KWARGS) - UNMODELLED:
        codes.append(7)
    return codes


def _absent_class() -> dict[str, str]:
    """Which sampler each absent setting refuses, read off production: ``shared`` (every
    sampler), ``cold`` (cold_mri only) or ``none``. The test pins it to what the model claims."""
    out = {}
    for f in ASSIGNED:
        base = baseline()
        absent = {**base, f: "Absent"}
        refused = {
            sampler: observe((sampler, absent, "Dflt", "NoNoise", 0)) == [9]
            for sampler in ("cold_mri", OTHERS[0])
        }
        out[f] = "shared" if refused[OTHERS[0]] else "cold" if refused["cold_mri"] else "none"
    return out


ABSENT_CLASS = _absent_class()


def absent_class(settings: dict[str, str]) -> str:
    """The class of the case's absent settings: the widest one any of them has."""
    classes = {ABSENT_CLASS[f] for f in ASSIGNED if settings[f] == "Absent"}
    return "Shared" if "shared" in classes else "Cold" if "cold" in classes else "None"


def bend_call(case: Case) -> str:
    sampler, settings, ls, noise, _ = case
    parts = [f"M.{'Alt' if settings[f[0]] in ('Alt', 'Other') else 'Dflt'}{{}}" for f in FIELDS]
    sm = "M.ColdMri{}" if sampler == "cold_mri" else "M.OtherSampler{}"
    lsx = "M.LsUnset{}" if ls == "Unset" else f"M.LsGiven{{M.{ls}{{}}}}"
    nzx = {
        "NoNoise": "M.NoNoise{}",
        "HasD": "M.HasNoise{M.Dflt{}}",
        "HasA": "M.HasNoise{M.Alt{}}",
        "Refused": "M.NoiseRefused{}",
    }[noise]
    ab = f"M.{absent_class(settings)}Absent{{}}"
    return f"M.enc(M.build({sm}, M.Gen{{{', '.join(parts)}}}, {ab}, {lsx}, {nzx}))"
