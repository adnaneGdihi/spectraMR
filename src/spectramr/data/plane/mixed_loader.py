"""One training epoch over two loaders: whole batches of simulated scans and of real ones.

Each side keeps its own reader, transform chain, collate and device feed; a batch holds one side
only. An epoch is one epoch of the simulated loader plus the real batches that make up
``real_share``, in an order permuted by the run's ``SeedPlan`` and the epoch. The real loader has
its own length, so mixed epoch ``e`` takes batches ``[e R, (e + 1) R)`` of its passes laid end to
end. Everything is a function of (seed, epoch), so a resume or a rank needs no kept state, and every
rank serves the same side at the same step.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from typing import Any

import torch

from spectramr.core.metrics.coil_manifold import as_complex_coils
from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan
from spectramr.data.batch_types import ANSWER_KEYS
from spectramr.data.plane.simulated_input import SimulatedInput
from spectramr.data.resumable_sampler import SkipOnceMixin

logger = logging.getLogger(__name__)

__all__ = ["REAL", "SIMULATED", "KindMixedLoader", "MixedLoader", "MixedPass", "as_simulated_view", "real_batches_for"]

SIMULATED, REAL = "simulated", "real"
#: Multi-coil k-space either side may serve as stacked real and imaginary channels.
_COIL_KEYS = ("input", "target", "measured_kspace", "kspace")


def real_batches_for(simulated: int, real_share: float) -> int:
    """Real batches beside ``simulated`` ones, so that they are ``real_share`` of the epoch."""
    return max(1, round(simulated * real_share / (1.0 - real_share)))


def as_simulated_view(image: torch.Tensor) -> torch.Tensor:
    """An axial slice of a RAS+ volume, ``[B, C, x, y]`` or ``[B, C, x, y, 1]``, as a simulated one lies:
    ``[B, C, y, x]`` with the front of the head in the first row."""
    if image.ndim == 5:
        image = image.squeeze(-1)
    if image.ndim != 4:
        raise ValueError(f"a slice of a pair is [B, C, x, y] or [B, C, x, y, 1], got {image.shape}")
    return image.transpose(-2, -1).flip(-2)


class MixedPass:
    """One epoch's two sides, unread, and the order their batches are served in."""

    def __init__(self, sides: dict[str, Iterator[Any]], order: list[str], mark: Any) -> None:
        self.sides, self.order, self._mark = sides, order, mark

    def interleave(self, sides: Mapping[str, Iterator[Any]]) -> Iterator[dict[str, Any]]:
        """The batches of ``sides`` (these sides, or a device feed of each) in the epoch's order."""
        try:
            for side in self.order:
                batch = next(sides[side], None)
                if batch is None:
                    raise RuntimeError(f"the {side} side of a mixed epoch ran out of batches")
                yield self._mark(side, batch)
        finally:
            for feed in sides.values():
                feed.close()  # ty: ignore[missing-attribute]

    def close(self) -> None:
        for side in self.sides.values():
            side.close()  # ty: ignore[missing-attribute]


class MixedLoader:
    """The training loader of ``data.mixed``. ``dataset`` and the other loader attributes are the
    simulated side's, which the condition controller reads."""

    #: Each side runs its own chain (``device_pass``).
    device_chain = None

    def __init__(
        self, simulated: Any, real: Any, real_share: float, plan: SeedPlan, *, coils: bool = True,
        ras_images: bool = False, simulated_input: SimulatedInput | None = None,
    ) -> None:  # fmt: skip
        for name, loader in ((SIMULATED, simulated), (REAL, real)):
            if (
                not isinstance(loader.sampler, SkipOnceMixin)
                or loader.batch_size is None
                or getattr(loader.dataset, "_plane_pops_patches", False)
            ):
                raise ValueError(
                    f"the {name} side of data.mixed must serve whole items in its own shuffled "
                    "order: a patch queue or a custom sampler has no batches to count"
                )
            if len(loader) == 0:
                raise ValueError(f"the {name} side of data.mixed serves no batch")
        if simulated.batch_size != real.batch_size:
            raise ValueError(f"batch sizes {simulated.batch_size} and {real.batch_size} differ")
        self.simulated, self.real = simulated, real
        self.real_share, self._plan, self._coil_batches = real_share, plan, coils
        self._ras_images = ras_images  #: the real side serves axial slices of RAS+ volumes
        self._simulated_input = simulated_input  #: acts on real training batches, never on held-out ones
        self.batches = {
            SIMULATED: len(simulated),
            REAL: real_batches_for(len(simulated), real_share),
        }
        self.dataset, self.sampler = simulated.dataset, simulated.sampler
        self.batch_size, self.num_workers = simulated.batch_size, simulated.num_workers
        self.collate_fn, self.pin_memory = simulated.collate_fn, simulated.pin_memory
        self._epoch = self._skip = 0
        self._layout: tuple | None = None

    @property
    def kinds(self) -> tuple[str, str]:
        """What the two sides serve, in the order of ``SIMULATED`` and ``REAL``."""
        return SIMULATED, REAL

    def __len__(self) -> int:
        return sum(self.batches.values())

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def skip_next_batches(self, batches: int) -> None:
        """Start the next epoch ``batches`` batches into its order (a mid-epoch resume)."""
        if not 0 <= batches <= len(self):
            raise ValueError(f"cannot skip {batches} of an epoch of {len(self)} batches")
        self._skip = batches

    def sharded(self, rank: int, world: int, *, pad: bool) -> MixedLoader:
        """Rank ``rank``'s share of each side; the order of the sides is the same on every rank."""
        sides = (s.sharded(rank, world, pad=pad) for s in (self.simulated, self.real))
        step = self._simulated_input
        return type(self)(
            *sides, self.real_share, self._plan, coils=self._coil_batches, ras_images=self._ras_images,
            simulated_input=None if step is None else replace(step, rank=rank),
        )  # fmt: skip

    def stamp(self) -> dict[str, Any]:
        """What an epoch holds, for provenance."""
        step = self._simulated_input
        return {
            **({} if step is None else {"simulated_input": step.record()}),
            "real_share": self.real_share,
            "realised_real_share": self.batches[REAL] / len(self),
            "batches_per_epoch": dict(self.batches),
            "real_batches_per_pass": len(self.real),
        }

    def order(self, epoch: int) -> list[str]:
        """Which side serves each batch of ``epoch``."""
        sides = [name for name, count in self.batches.items() for _ in range(count)]
        rng = self._plan.numpy_generator(SeedStream.MIXED_ORDER, epoch)
        return [sides[i] for i in rng.permutation(len(sides))]

    def device_pass(self) -> MixedPass:
        """The next epoch for the device feed, which opens one feed per side."""
        from spectramr.data.plane.device_chain import served_batches

        return self._open(served_batches)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        from spectramr.data.plane.device_host import host_batches

        opened = self._open(lambda loader: iter(host_batches(loader)))
        return opened.interleave(opened.sides)

    def _open(self, served: Callable[[Any], Iterator[Any]]) -> MixedPass:
        epoch, skip = self._epoch, self._skip
        self._epoch, self._skip = epoch + 1, 0
        order = self.order(epoch)
        gone, left = order[:skip], order[skip:]
        first_name, second_name = self.kinds
        logger.info(
            "[mixed] epoch %d: %d %s and %d %s batches left of %d and %d",
            epoch, left.count(SIMULATED), first_name, left.count(REAL), second_name,
            self.batches[SIMULATED], self.batches[REAL],
        )  # fmt: skip
        first = epoch * self.batches[REAL] + gone.count(REAL)
        sides = {
            SIMULATED: self._simulated(served, epoch, gone.count(SIMULATED)),
            REAL: self._real(served, first, left.count(REAL)),
        }
        return MixedPass(sides, left, self._training_mark(first))

    def _training_mark(self, first: int) -> Callable[[str, Mapping[str, Any]], dict[str, Any]]:
        """:meth:`_marked`, then the simulated inputs of the real batches, counted from ``first``."""
        if (step := self._simulated_input) is None:
            return self._marked
        numbers = itertools.count(first)

        def mark(side: str, batch: Mapping[str, Any]) -> dict[str, Any]:
            out = self._marked(side, batch)
            return step(out, next(numbers)) if side == REAL else out

        return mark

    def _simulated(self, served: Any, epoch: int, skip: int) -> Iterator[Any]:
        self.simulated.set_epoch(epoch)
        self.simulated.sampler.skip_next_epoch(self._samples(self.simulated, skip))
        yield from served(self.simulated)

    def _real(self, served: Any, first: int, count: int) -> Iterator[Any]:
        """``count`` batches from batch ``first`` of the real loader's passes laid end to end."""
        while count:
            number, start = divmod(first, len(self.real))
            take = min(count, len(self.real) - start)
            self.real.set_epoch(number)
            if set_pass := getattr(self.real.dataset, "set_pass", None):
                set_pass(number)
            begin, end = (self._samples(self.real, b) for b in (start, start + take))
            self.real.sampler.skip_next_epoch(begin, take=end - begin)
            yield from served(self.real)
            first, count = first + take, count - take

    @staticmethod
    def _samples(loader: Any, batches: int) -> int:
        return min(batches * loader.batch_size, len(loader.sampler))

    def mark_real(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """A held-out real batch in the form a real training batch takes."""
        return self._marked(REAL, batch)

    def _marked(self, side: str, batch: Mapping[str, Any]) -> dict[str, Any]:
        """``batch`` with complex coil channels, its side, and which answers it carries."""
        out = dict(batch)
        if self._ras_images and side == REAL:
            out |= {key: as_simulated_view(out[key]) for key in ("input", "target")}
        for key in _COIL_KEYS:  # an image stack (a session's contrasts) is not coil channels
            if isinstance(out.get(key), torch.Tensor) and self._coil_batches:
                out[key] = as_complex_coils(out[key], name=key)
        layout = tuple(tuple(out[key].shape[1:]) for key in ("input", "target"))
        if self._layout is None:
            self._layout = layout
        elif layout != self._layout:
            raise ValueError(
                f"data.mixed: a {side} batch holds input and target of {layout} [coils, y, x], and "
                f"the batches before it {self._layout}. Give both sides one matrix and coil count."
            )
        out["data_side"] = side
        out["available"] = {name: name in out for name in ANSWER_KEYS}
        return out


class KindMixedLoader(MixedLoader):
    """The training loader of ``scanner_twin.item_mix``: the ``real`` side is simulated too, of the
    other item kind. Both serve the layout of the first side, whose neighbour slices the second
    side's batches did not acquire: they are zero."""

    def stamp(self) -> dict[str, Any]:
        first, second = self.kinds
        return {
            "item_mix": {second: self.real_share},
            "realised_share": self.batches[REAL] / len(self),
            "batches_per_epoch": {first: self.batches[SIMULATED], second: self.batches[REAL]},
        }

    @property
    def kinds(self) -> tuple[str, str]:
        return self.simulated.dataset.config.item, self.real.dataset.config.item

    def _marked(self, side: str, batch: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(batch)
        out["data_side"] = self.kinds[side == REAL]
        k = self.simulated.dataset.config.neighbor_slices
        if k and "neighbor_contrasts" not in out:
            observed = out["observed_contrasts"]
            batch_size, contrasts, *size = observed.shape
            out["neighbor_contrasts"] = observed.new_zeros((batch_size, 2 * k * contrasts, *size))
        return out
