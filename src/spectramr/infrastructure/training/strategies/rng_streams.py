"""Per-rank CPU random streams that survive a checkpoint resume.

Several strategies (SSDU split and noise, the EI group draw, the ambient diffusion split, the
physics-equivariant SSL operator draw) own a ``torch.Generator`` drawn from the run's seed plan
(``core.seeding``). Seeded identically on every rank, each rank would draw the same split or group
element at every step, so the plan keys these streams by data rank. These helpers build the stream and
carry its state through the base ``strategy_state_dict``, which saves the attributes a strategy names
in ``checkpointed_streams``.

The checkpoint holds rank 0's state only (rank 0 is the only process that reaches the save). Rank 0
resumes its saved stream exactly; every other rank reseeds from a digest of that saved state and its
own rank (stream ``stream_resume``): a deterministic continuation, distinct across ranks, that neither
replays the rank's original sequence nor copies rank 0's.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch

from spectramr.core.data_rank import data_rank
from spectramr.core.seeding import SeedPlan, generator_from_seed, require_plan

__all__ = [
    "generator_states",
    "host_seeds",
    "restore_generator_states",
    "run_plan",
    "shared_generator",
    "stacked_sample_draws",
    "strategy_generator",
    "validation_generator",
    "validation_sample_generators",
    "validation_sample_seeds",
    "validation_seed",
]


def run_plan() -> SeedPlan:
    """The run's installed seed plan, keyed to this process's data rank."""
    return replace(require_plan(), data_rank=data_rank())


def strategy_generator(
    stream: str, component: str, split_root: int | None = None
) -> torch.Generator:
    """A CPU generator on ``stream`` (``strategy_rng`` or ``strategy_split``) for one component.

    ``split_root`` is a strategy's own ``split_seed`` field, which stands in for ``run.seeds.split``.
    """
    plan = run_plan()
    return (plan if split_root is None else replace(plan, split=split_root)).generator(
        stream, component
    )


def shared_generator(stream: str, component: str) -> torch.Generator:
    """A CPU generator that draws the same on every rank, for a choice of which layers a step calls."""
    return replace(require_plan(), data_rank=0).generator(stream, component)


def host_seeds(count: int, generator: torch.Generator) -> list[int]:
    """``count`` seeds below 2**31 - 1 drawn from a CPU ``generator``, so no device is read."""
    return torch.randint(0, 2**31 - 1, (count,), generator=generator).tolist()


def validation_seed(component: str, batch: int = 0, split_root: int | None = None) -> int:
    """The fixed seed of one component's validation draw for batch ``batch``, below 2**31."""
    plan = run_plan()
    plan = plan if split_root is None else replace(plan, split=split_root)
    return plan.stream("validation_draw", component, int(batch)) % (2**31 - 2**16)


def validation_generator(
    component: str,
    batch: int = 0,
    device: str | torch.device = "cpu",
    split_root: int | None = None,
) -> torch.Generator:
    return generator_from_seed(validation_seed(component, batch, split_root), device)


def validation_sample_generators(
    component: str, batch: Any, rows: int, split_root: int | None = None
) -> list[torch.Generator]:
    """One CPU generator per row, seeded by that row's ``(file_id, slice_index)`` alone.

    A row's draw is then independent of the batch size and of its position in the batch.
    ``rows`` a multiple of the ids (depth folded into the batch, depth-minor) keys each depth
    plane by its index as well; whole volumes carry no ``slice_index`` and start at slice 0.

    Raises:
        ValueError: ``batch`` lacks ``file_id``, or ``slice_index`` for single slices, or they do
            not divide ``rows``.
    """
    get = batch.get if hasattr(batch, "get") else (lambda _k: None)
    ids = get("file_id")
    ids = [ids] if isinstance(ids, str) else [str(i) for i in ids or ()]
    slices = get("slice_index")
    if slices is None and rows > len(ids) > 0:
        slices = [0] * len(ids)
    missing = ([] if ids else ["file_id"]) + (["slice_index"] if slices is None else [])
    if missing:
        raise ValueError(
            f"The validation batch carries no {missing}, which key each sample's {component} "
            "split; a batch-wide draw would make val_loss depend on the batch size."
        )
    slices = torch.as_tensor(slices).reshape(-1).tolist()
    if len(ids) != len(slices) or rows % len(ids):
        raise ValueError(
            f"{rows} row(s) but {len(ids)} file_id(s) and {len(slices)} slice_index(es)."
        )
    depth = rows // len(ids)
    plan = run_plan()
    plan = plan if split_root is None else replace(plan, split=split_root)
    return [
        plan.generator(
            "validation_draw", component, f"{fid}|{int(sl)}" + (f"|{j}" if depth > 1 else "")
        )
        for fid, sl in zip(ids, slices, strict=True)
        for j in range(depth)
    ]


def validation_sample_seeds(
    component: str, batch: Any, rows: int, split_root: int | None = None
) -> list[int]:
    """One int seed per row, the first draw of that row's :func:`validation_sample_generators` stream."""
    gens = validation_sample_generators(component, batch, rows, split_root)
    return [int(torch.randint(0, 2**31 - 1, (1,), generator=g)) for g in gens]


def stacked_sample_draws(
    draw: Callable[..., torch.Tensor],
    sample_generators: Sequence[torch.Generator],
    rows: int,
    shape: tuple[int, ...],
    batch_generator: torch.Generator | None = None,
) -> torch.Tensor:
    """``draw(shape)`` from each row's own generator, stacked on axis 1: ``(shape[0], rows, ...)``.

    Raises:
        ValueError: not one generator per row, or a batch generator passed as well.
    """
    if batch_generator is not None or len(sample_generators) != rows:
        raise ValueError(
            f"sample_generators needs one generator per sample ({rows}) and no batch "
            f"generator; got {len(sample_generators)}, generator={batch_generator is not None}."
        )
    return torch.stack([draw(shape, generator=g) for g in sample_generators], dim=1)


def generator_states(owner: Any, names: Iterable[str]) -> dict[str, torch.Tensor]:
    """``{name: state}`` for the named generator attributes of ``owner``."""
    return {name: getattr(owner, name).get_state() for name in names}


def restore_generator_states(owner: Any, states: Mapping[str, torch.Tensor] | None) -> None:
    """Restore the generators captured by :func:`generator_states` (rank 0's).

    A missing or empty mapping (a checkpoint written before the streams were
    saved) leaves the freshly seeded generators untouched.
    """
    if not states:
        return
    rank = data_rank()
    for name, state in states.items():
        generator = getattr(owner, name, None)
        if not isinstance(generator, torch.Generator):
            raise ValueError(
                f"checkpoint carries a random stream {name!r} that "
                f"{type(owner).__name__} does not own."
            )
        # set_state takes a CPU ByteTensor; a CUDA map_location moves it.
        saved = state.detach().to("cpu", torch.uint8)
        if rank == 0:
            generator.set_state(saved)
            continue
        digest = hashlib.blake2b(saved.numpy().tobytes(), digest_size=8).digest()
        plan = SeedPlan(master=int.from_bytes(digest, "big") >> 1, data_rank=rank)
        generator.set_state(plan.generator("stream_resume", name).get_state())
