"""Cases, the Python observation and the Bend program for the model-input selection set.

Each case is a collated mapping, a container (the mapping itself, or the TrainingBatch
``BatchAdapter.from_dict`` builds from it) and one declared field. Every value is a
distinct sentinel tensor, so the key ``read_batch_field`` picked is read off the returned
object by identity.
"""

from __future__ import annotations

import json
import random

import torch

from spectramr.core.coil_map_names import COIL_MAP_ALIASES
from spectramr.data import batch_types as bt

CORE = ("input", "target", "mask")
#: Metadata keys: published fields, the repetition stack, and names a fallback chain uses.
META = ("measured_kspace", "kspace", "image", "acceleration_mask", "kspace_reps", "slice_idx")
NEVER = "declared_but_never_carried"
KEYS = (*CORE, *COIL_MAP_ALIASES, *META, NEVER)
IDS = {k: i for i, k in enumerate(KEYS)}
BOXES = ("Mapping", "Batch")
SEED, N_MAPPINGS, CHUNK = 20261122, 240, 200

Case = tuple[str, str, int]  # (box, declared field, mapping index)
Outcome = tuple  # ("Picked", key) | ("Absent",) | ("Refused",)


def mappings() -> list[dict]:
    """Seeded collated mappings: keys carried, None, or absent; coil spellings agreeing or not."""
    rng = random.Random(SEED)
    out = []
    for n in range(N_MAPPINGS):
        d: dict = {}
        for k in (*CORE, *META):
            r = rng.random()
            if r < 0.55 or (k == "input" and r < 0.9):
                d[k] = torch.full((1,), float(IDS[k]))
            elif r < 0.65:
                d[k] = None
        spellings = rng.sample(COIL_MAP_ALIASES, rng.choice((0, 0, 1, 1, 2, 3)))
        agree = n % 3 != 0
        for j, k in enumerate(spellings):
            # Agreeing spellings carry equal maps in distinct tensors, so identity names one.
            d[k] = torch.full((1,), 99.0 if agree else 99.0 + j)
        if rng.random() < 0.1 and COIL_MAP_ALIASES[-1] not in d:
            d[COIL_MAP_ALIASES[-1]] = None
        out.append(d)
    return out


def cases() -> list[Case]:
    return [(box, k, i) for i in range(N_MAPPINGS) for box in BOXES for k in KEYS]


def present(d: dict) -> tuple[str, ...]:
    return tuple(k for k in KEYS if d.get(k) is not None)


def observe(d: dict, box: str, name: str) -> Outcome:
    """What read_batch_field answers for ``name`` on the mapping or on its TrainingBatch."""
    try:
        batch = bt.BatchAdapter.from_dict(d) if box == "Batch" else d
        got = bt.read_batch_field(batch, name)
    except ValueError:
        return ("Refused",)
    if got is None:
        return ("Absent",)
    hit = [k for k, v in d.items() if v is got]
    return ("Picked", hit[0]) if len(hit) == 1 else ("Picked", f"<not a carried key: {got!r}>")


def facts(d: dict, box: str, name: str) -> tuple:
    """The model's inputs; admission is observed, not recomputed.

    A batch is admitted when from_dict builds it; a mapping when resolve_coil_maps, the
    owner read_batch_field checks every mapping read against, does not refuse it.
    """
    admit = bt.BatchAdapter.from_dict if box == "Batch" else bt.resolve_coil_maps
    try:
        admit(d)
    except ValueError:
        return (box, name, present(d), False)
    return (box, name, present(d), True)


def bend_program(rows: list[tuple]) -> str:
    fam = ", ".join(str(IDS[k]) for k in COIL_MAP_ALIASES)

    def call(row: tuple) -> str:
        box, name, ps, ok = row
        lst = ", ".join(str(IDS[k]) for k in ps)
        return f"out(M.select(M.{box}{{}}, {IDS[name]}, [{lst}], fam(), {ok}{{}}))"

    # One def per chunk: a single list literal of thousands of calls overflows bend's stack.
    chunks = [rows[i : i + CHUNK] for i in range(0, len(rows), CHUNK)]
    defs = "".join(
        f"def c{j}() -> List<List<U32>>:\n  [{', '.join(call(r) for r in chunk)}]\n\n"
        for j, chunk in enumerate(chunks)
    )
    return (
        "import Base\nimport ./model.bend as M\n\n"
        f"def fam() -> +List<U32>:\n  [{fam}]\n\n"
        "def out(r: M.Read) -> List<U32>:\n  match r:\n"
        "    case M.Picked{+k}:\n      [1, k]\n"
        "    case M.Absent{}:\n      [2]\n"
        "    case M.Refused{}:\n      [0]\n\n"
        f"{defs}def main() -> List<List<List<U32>>>:\n"
        f"  [{', '.join(f'c{j}()' for j in range(len(chunks)))}]\n"
    )


def decode_all(stdout: str) -> list[Outcome]:
    """The last stdout line holds one list of codes per chunk."""
    return [decode(c) for chunk in json.loads(stdout.strip().splitlines()[-1]) for c in chunk]


def decode(code: list[int]) -> Outcome:
    if code == [0]:
        return ("Refused",)
    if code == [2]:
        return ("Absent",)
    return ("Picked", KEYS[code[1]])
