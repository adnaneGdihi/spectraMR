"""Cases, the Python observation and the Bend program for the DC application gate.

A case is one strategy class, the declared ``physics.data_consistency.enabled``, whether
the generator owns a ``dc_layer``, the phase, which of ``measured_kspace`` / ``kspace`` /
``mask`` the batch carries, and the model's ``input_type`` with the conversion flag. The
class's own ``_prepare_batch_context`` (training) or ``validation_batch_context``
(validation), resolved through its MRO, runs on a stub; every batch tensor is filled with
a distinct value, so the source and the mask the context carries are read back by value.
"""

from __future__ import annotations

import functools
import itertools
import json
from types import SimpleNamespace

import torch
from torch import nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from spectramr.infrastructure.training.strategy_helpers import StrategyInitializationHelper

#: The sentinel value each batch key is filled with.
FILL = {"input": 1.0, "measured_kspace": 2.0, "kspace": 3.0, "mask": 4.0, "target": 5.0}
SOURCE = {2.0: "Measured", 3.0: "Reference", 1.0: "ModelInput"}
PHASES = ("Train", "Val")
#: The methods the proven route is made of, and the class each must resolve to.
GATE = {
    "_prepare_batch_context": "ReconstructionStepMixin",
    "_prepare_batch_context_reconstruction": "ReconstructionMixin",
    "validation_batch_context": "ReconstructionStepMixin",
    "validation_step": "ReconstructionTrainingStrategy",
    "_owns_dc_layer": "ReconstructionStepMixin",
}
#: Classes inventoried as unverified (their own DC path or validation context). A ratchet:
#: it may only fall as classes move onto the proven gate (constitution Article 18).
UNVERIFIED_CEILING = 127

Facts = tuple[bool, bool, str, bool, bool, bool, bool]  # d, layer, phase, m, k, kin, mk
Case = tuple[str, bool, bool, str, bool, bool, bool, str, bool]
Outcome = tuple  # ("Apply", source, mask) | ("Skip",) | ("Refuse",)


@functools.cache
def classes() -> dict[str, type]:
    out = {}
    for path in sorted(set(TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values())):
        module, name = path.rsplit(".", 1)
        out[name] = getattr(__import__(module, fromlist=[name]), name)
    return out


def owner(cls: type, name: str) -> str | None:
    return next((k.__name__ for k in cls.__mro__ if name in k.__dict__), None)


# Overrides that call the gate's own method first and only ADD non-DC keys to its context.
# They stay in the differential, which drives their real MRO, so the claim is checked, not assumed.
DELEGATING_OVERRIDES: dict[str, str] = {
    "XFieldFMStrategy": (
        "adds field_strength to super().validation_batch_context; DC keys untouched"
    ),
}


def route(cls: type) -> str | None:
    """None when the class runs the proven gate; otherwise why it is unverified."""
    if not issubclass(cls, ReconstructionTrainingStrategy):
        return "not a ReconstructionTrainingStrategy"
    if getattr(cls, "applies_data_consistency_itself", None) is not None:
        return "applies_data_consistency_itself"
    if cls.__name__ in DELEGATING_OVERRIDES:
        return None
    off = sorted(n for n, o in GATE.items() if owner(cls, n) != o)
    return f"overrides {', '.join(f'{n} ({owner(cls, n)})' for n in off)}" if off else None


def gate_classes() -> list[str]:
    return [n for n, c in classes().items() if route(c) is None]


def cases() -> list[Case]:
    bools = (False, True)
    space = list(
        itertools.product(bools, bools, PHASES, bools, bools, bools, ("image", "kspace"), bools)
    )
    return [(n, *f) for n in gate_classes() for f in space]


def facts(case: Case) -> Facts:
    _, d, layer, phase, m, k, mk, input_type, converted = case
    return (d, layer, phase, m, k, input_type == "kspace" and not converted, mk)


def _stub(cls: type, layer: bool, input_type: str, converted: bool) -> object:
    if cls.__name__ in DELEGATING_OVERRIDES:
        # A real (bare) instance, so the override's zero-argument super() reaches the gate.
        stub = object.__new__(type(f"Stub{cls.__name__}", (cls,), {"generator_model": None}))
    else:
        methods = {n: getattr(cls, n) for n in GATE}
        stub = type(f"Stub{cls.__name__}", (), methods)()
    gen = nn.Module()
    if layer:
        gen.dc_layer = nn.Identity()
    stub.generator_model = gen
    stub.validates_on_batch_context = cls.validates_on_batch_context
    stub.env = SimpleNamespace(config=SimpleNamespace(model=SimpleNamespace(input_type=input_type)))
    stub.state = None
    stub._input_converted_to_image = converted
    return stub


def _batch(m: bool, k: bool, mk: bool) -> dict[str, torch.Tensor]:
    keep = {"input", "target"} | {
        n for n, on in (("measured_kspace", m), ("kspace", k), ("mask", mk)) if on
    }
    return {n: torch.full((1, 2, 4, 4), v) for n, v in FILL.items() if n in keep}


def observe(case: Case) -> Outcome:
    name, d, layer, phase, m, k, mk, input_type, converted = case
    stub = _stub(classes()[name], layer, input_type, converted)
    try:
        StrategyInitializationHelper.initialize_data_consistency(stub, use_dc=d)
    except ConfigurationError:
        return ("Refuse",)
    batch = _batch(m, k, mk)
    inp, tgt = batch["input"], batch["target"]
    try:
        if phase == "Train":
            ctx = stub._prepare_batch_context(inp, tgt, batch=batch)
        else:
            ctx = stub.validation_batch_context(inp, tgt, batch)
    except ConfigurationError:
        return ("Refuse",)
    if not ctx or not ctx.get("use_dc"):
        return ("Skip",)
    src, mask = ctx.get("measured_kspace"), ctx.get("mask")
    source = SOURCE.get(float(src.flatten()[0])) if isinstance(src, torch.Tensor) else None
    acquired = isinstance(mask, torch.Tensor) and bool((mask == FILL["mask"]).all())
    return ("Apply", source or f"<other: {src!r}>", "Acquired" if acquired else "Substituted")


def bend_program(rows: list[Facts]) -> str:
    def b(x: bool) -> str:
        return "True{}" if x else "False{}"

    def call(r: Facts) -> str:
        d, layer, phase, m, k, kin, mk = r
        args = ", ".join((b(d), b(layer), f"M.{phase}{{}}", b(m), b(k), b(kin), b(mk)))
        return f"out(M.plan({args}))"

    return (
        "import Base\nimport ./model.bend as M\n\n"
        "def src(s: M.Src) -> U32:\n  match s:\n"
        "    case M.Measured{}:\n      0\n    case M.Reference{}:\n      1\n"
        "    case M.ModelInput{}:\n      2\n\n"
        "def msk(k: M.Mask) -> U32:\n  match k:\n"
        "    case M.Acquired{}:\n      0\n    case M.Substituted{}:\n      1\n\n"
        "def out(p: M.Plan) -> List<U32>:\n  match p:\n"
        "    case M.Apply{+s, +k}:\n      [1, src(s), msk(k)]\n"
        "    case M.Skip{}:\n      [2]\n    case M.Refuse{}:\n      [0]\n\n"
        f"def main() -> List<List<U32>>:\n  [{', '.join(call(r) for r in rows)}]\n"
    )


def decode_all(stdout: str) -> list[Outcome]:
    return [decode(c) for c in json.loads(stdout.strip().splitlines()[-1])]


def decode(code: list[int]) -> Outcome:
    if code == [0]:
        return ("Refuse",)
    if code == [2]:
        return ("Skip",)
    return (
        "Apply",
        ("Measured", "Reference", "ModelInput")[code[1]],
        ("Acquired", "Substituted")[code[2]],
    )
