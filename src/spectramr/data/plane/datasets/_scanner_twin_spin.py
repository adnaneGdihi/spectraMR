"""``data.scanner_twin.spin_physics`` in the plays of an item: the pools, the labelled blood, the way of the
patient and the history of the blood that ``spectramr_io.spin_play`` follows. All data is SIMULATED."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.core import spin_physics as spins
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_published import measured_table

__all__ = ["SPIN", "SpinPlay", "spin_facts", "spin_options", "with_physics"]

#: The engine option that holds the :class:`SpinPlay` of a protocol.
SPIN = "spin_physics"


def excitations_s(seq: Any) -> np.ndarray:
    """The time of every excitation of ``seq``; those that read nothing, such as dummies, lie at its
    repetition time before and after the others."""
    count = part(SPIN, "scanner_errors", ("excitations",)).excitations(seq)
    events = seq.timeline()
    seen = {e.repetition: e.t_excitation_s for e in events}
    order, every = sorted(seen), np.arange(count)
    first, last, tr = order[0], order[-1], float(events[0].tr_s)
    out = np.interp(every, order, [seen[r] for r in order])
    out += tr * (np.minimum(every - first, 0) + np.maximum(every - last, 0))
    return out


class SpinPlay:
    """The block for one protocol. The pools of a layer are made once for the plays of a scan."""

    def __init__(self, row: Any, protocol: Any, cbf: Any = None) -> None:
        self.row, self.protocol = row, protocol
        self.cbf = cbf  #: the measured blood flow of each tissue, or None
        self._kept: dict[int, tuple[Any, Any]] = {}

    def _pools(self, layer: Any) -> Any:
        if id(layer) not in self._kept:
            self._kept[id(layer)] = (layer, spins.pools_for(layer, self.row.pools))
        return self._kept[id(layer)][1]

    def __call__(self, seq: Any, layers: Any, scanner: Any) -> tuple[Any, dict[str, Any]]:
        """``scanner``, whose motion the way of the patient replaces, and the ``physics`` argument of
        ``play`` for one layer or of ``play_volume`` for a list of them."""
        row, given = self.row, {}
        stack = layers if isinstance(layers, list) else [layers]
        if row.pools is not None:
            pools = tuple(map(self._pools, stack))
            given["pools"] = pools if isinstance(layers, list) else pools[0]
        if row.labelled_blood is not None and self.protocol.asl is not None:
            [layer], times = stack, excitations_s(seq)
            given["label"] = spins.label_of(
                layer, row.labelled_blood, self.protocol, times, cbf=self.cbf
            )
        if row.blood_history is not None and getattr(stack[0], "flow", None) is not None:
            given["flow"] = spins.history_of(row.blood_history)
        errors = scanner.errors
        if row.follow_motion and errors is not None and errors.motion is not None:
            given["path"] = spins.path_of(errors.motion, excitations_s(seq))
            scanner = replace(scanner, errors=replace(errors, motion=None))
        return scanner, {"physics": spins.physics(**given)} if given else {}


def spin_options(config: Any, protocol: Any) -> dict[str, Any]:
    """The entry of the engine options for ``protocol``; none without the block."""
    row = config.spin_physics
    if row is None:
        return {}
    return {SPIN: SpinPlay(row, protocol, measured_table(config, "cerebral_blood_flow"))}


def with_physics(
    options: Mapping[str, Any], seq: Any, layers: Any, scanner: Any
) -> tuple[Any, dict[str, Any]]:
    """``(scanner, options)`` as the library's players take them, for the maps ``layers`` of one play."""
    given = {name: value for name, value in options.items() if name != SPIN}
    if (spin := options.get(SPIN)) is None:
        return scanner, given
    scanner, physics = spin(seq, layers, scanner)
    return scanner, given | physics


def spin_facts(config: Any) -> dict[str, Any]:
    """What provenance says of the block; empty without it."""
    if (row := config.spin_physics) is None:
        return {}
    facts: dict[str, Any] = {
        "settings": stated(row),
        "played": "every protocol by the sequence engine",
    }
    if row.pools is not None:
        facts["pool_values"] = "ASSUMPTIONS of spectramr_io unless given above"
    if row.labelled_blood is not None:
        facts["blood_flow_and_arrival"] = "tables of spectramr_io.perfusion_kinetics unless given"
    if row.follow_motion:
        facts["motion"] = "scanners.*.errors.motion, linear between the excitations"
    return {SPIN: facts}
