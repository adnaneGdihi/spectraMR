"""The bridge opens the seats its plan names, each once (``construct/network_seat``).

The theorem states that the proven seat model, on the arm's facts, opens exactly the
seats ``bridge_seat_plan`` returned; for a refused plan it names a seat that does not
exist, which the kernel refutes. That each seat is undone once is the law set's.
"""

from __future__ import annotations

from spectramr.infrastructure.validation.plan_facts.facts import ArmFacts
from spectramr.infrastructure.validation.plan_facts.plan_parts import (
    Ids,
    Theorem,
    Unverified,
    bend_bool,
    plan_part,
)

NAME = "network_units_inverted_once_before_dc"

_UNITS = {"none": "UNone", "noise": "UNoise", "noise_log1p": "ULog1p", "noise_asinh": "UAsinh"}
_SEATS = ("noise", "noise_log1p", "noise_asinh", "log1p", "image_ifft")

PRELUDE = """\
def seat_code(s: NS.Seat) -> U32:
  match s:
    case NS.SNoise{}:
      0
    case NS.SNoiseLog1p{}:
      1
    case NS.SNoiseAsinh{}:
      2
    case NS.SLog1p{}:
      3
    case NS.SImage{}:
      4

def seats_are(ss: +List<NS.Seat>, ns: +List<U32>) -> Bool:
  match ss:
    case Nil{}:
      match ns:
        case Nil{}:
          True{}
        case Con{+n, +rest}:
          False{}
    case Con{+h, +t}:
      match ns:
        case Nil{}:
          False{}
        case Con{+n, +rest}:
          Bool.and(U32.is_eq(seat_code(h), n), seats_are(t, rest))

def opens(p: NS.Plan, ns: +List<U32>) -> Bool:
  match p:
    case NS.Seats{+ss}:
      seats_are(ss, ns)
    case NS.Refused{+rs}:
      False{}
"""


@plan_part(NAME, alias="NS", model="construct/network_seat/model.bend")
def render(facts: ArmFacts, i: Ids) -> Theorem | Unverified | None:
    s = facts.seat
    if s is None:
        return None
    if s.error is not None:
        return Unverified(NAME, f"the seat inputs could not be read: {s.error}", unread=True)
    units = _UNITS.get(s.units, "UUnknown") if isinstance(s.units, str) else "UUnknown"
    backbone = "NS.Backbone{" + ", ".join(bend_bool(f) for f in s.backbone) + "}"
    plan = (
        f"NS.decide(NS.{units}{{}}, {bend_bool(s.pure)}, {bend_bool(s.log_compress)}, "
        f"{bend_bool(s.loader_log)}, {bend_bool(s.sigma_supplied)}, {backbone})"
    )
    # A refused plan claims a seat no code names, so the kernel refutes it whatever the model says.
    codes = [len(_SEATS)] if s.seats is None else [_SEATS.index(x) for x in s.seats]
    return Theorem(NAME, f"opens({plan}, [{', '.join(map(str, codes))}])", PRELUDE)
