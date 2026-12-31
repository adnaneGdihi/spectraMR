"""One decoder-only transformer over the blocks of a scan session, read in any order.

A block is predicted from the blocks before it, so the order decides the question: physics then scan
is a simulator, scan then physics is an inversion, scan by scan is a forecast of the next scan from
its settings. All pixels of a block are predicted together, given the earlier blocks.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

import torch
from torch import nn

from spectramr.core.scan_blocks import BLOCKS, Instance, instances_of, setting_column
from spectramr.infrastructure.physics.signal_models.contrast_formulas import contrast_signal
from spectramr.models.blocks.cached_transformer import Cache, CachedDecoder
from spectramr.models.multi_param.scan_block_heads import BlockEmbedding, BlockHead
from spectramr.models.registry import register_model

__all__ = ["ScanWorldModel"]

#: A block's value and where it is known, ``[B, scans, C, H, W]`` or ``[B, scans, C]``; one scan for
#: a block of the whole session.
Blocks = Mapping[str, tuple[torch.Tensor, torch.Tensor]]
#: The value and the known share of one instance, in the model's units.
Coded = dict[Instance, tuple[torch.Tensor, torch.Tensor]]
#: TR, TE, TI (s) and b (ms/um^2), the arguments of the signal formulas.
_TIMING = [setting_column(name) for name in ("tr_s", "te_s", "ti_s", "b_ms_um2")]
_FORMULA = setting_column("formula")


@register_model(
    name="scan_world_model",
    training_mode="scan_world",
    spatial_dims=(2,),
    input_domain="image",
    output_domain="image",
)
class ScanWorldModel(nn.Module):
    """``forward(scans)`` is the clean image of each scan; with ``blocks`` and ``order``, the
    predicted distribution of every block given those before it (:meth:`predict`); with ``blocks``
    and ``ask``, the answer to each block asked for (:meth:`generate`). A sharded network has its
    weights at hand in ``forward`` alone."""

    shard_blocks = ("decoder.layers",)

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        num_coils: int = 4,
        image_size: tuple[int, int] = (128, 128),
        patch_size: int = 16,
        width: int = 384,
        depth: int = 8,
        heads: int = 6,
        mixtures: int = 8,
        signal_prior: bool = True,
    ) -> None:
        super().__init__()
        if in_channels != out_channels:
            raise ValueError(f"one image per scan: {in_channels} channels in, {out_channels} out")
        if any(n % patch_size for n in image_size):
            raise ValueError(f"image_size {image_size} is not a multiple of {patch_size}")
        self.num_scans, self.patch, self.signal_prior = in_channels, patch_size, signal_prior
        self.in_channels = in_channels
        self.grid = (image_size[0] // patch_size, image_size[1] // patch_size)
        self.channels = {
            name: row.channels * (num_coils if name == "coils" else 1)
            for name, row in BLOCKS.items()
        }
        self.embed = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        for name, row in BLOCKS.items():
            self.embed[name] = BlockEmbedding(row.kind, self.channels[name], patch_size, width)
            self.heads[name] = BlockHead(row.kind, self.channels[name], patch_size, width, mixtures)
        self.place = nn.Parameter(torch.randn(self.grid[0] * self.grid[1], width) * 0.02)
        self.scan = nn.Parameter(torch.randn(in_channels, width) * 0.02)
        self.ask = nn.Parameter(torch.randn(len(BLOCKS), width) * 0.02)
        self.hold = nn.Parameter(torch.randn(len(BLOCKS), width) * 0.02)
        if signal_prior:
            self.prior = BlockEmbedding("image", 1, patch_size, width)
        self.decoder = CachedDecoder(width, depth, heads)

    def forward(
        self,
        x: torch.Tensor,
        blocks: Blocks | None = None,
        order: Sequence[Instance] | None = None,
        ask: Sequence[str | Instance] | None = None,
    ) -> torch.Tensor | dict[str, dict[str, torch.Tensor]]:
        if blocks is not None:
            if order is None and ask is not None:
                return self.generate(blocks, ask)
            if order is not None and ask is None:
                return self.predict(blocks, order)
            raise ValueError("blocks need the order they are read in, or what to ask: one of them")
        scans = x.unsqueeze(2)
        given = {"scan": (scans, torch.ones_like(scans))}
        return self.generate(given, ["clean"])["clean"]["value"].squeeze(2)

    # -- one pass over a whole session ------------------------------------------------------------

    def predict(
        self, blocks: Blocks, order: Sequence[Instance]
    ) -> dict[str, dict[str, torch.Tensor]]:
        """The distribution of each block given those before it in ``order``, with ``target`` (the
        block in the model's units) and ``known``."""
        coded = self._coded(blocks)
        if sorted(order) != sorted(coded):
            raise ValueError(f"order is not a permutation of the {len(coded)} blocks")
        held = [self._content(coded, one) for one in order]
        asked = [self._query(coded, one, order[:i]) for i, one in enumerate(order)]
        rank = self._ranks(held)
        row, column = rank[:, None], rank[None]
        # Rows read columns: contents read contents up to their own block; a question reads the
        # contents before its block, and the other questions of its block.
        _, cache = self.decoder(torch.cat(held, dim=1), column <= row)
        mask = torch.cat([column < row, column == row], dim=1)
        out, _ = self.decoder(torch.cat(asked, dim=1), mask, cache)
        parts = out.split([a.shape[1] for a in asked], dim=1)
        read: dict[str, list[dict[str, torch.Tensor]]] = {}
        for one, tokens in sorted(zip(order, parts, strict=True), key=lambda row: row[0]):
            target, known = coded[one]
            row_of = self.heads[one[0]](tokens, self.grid) | {"target": target, "known": known}
            read.setdefault(one[0], []).append(row_of)
        return self._by_block(read)

    # -- block by block ---------------------------------------------------------------------------

    def generate(
        self,
        given: Blocks,
        ask: Sequence[str | Instance],
        *,
        sample: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """The blocks ``ask`` one after the other, each from ``given`` and those already generated.

        Every answer holds its distribution and ``value``, in physical units: the centre of the
        distribution (of its likeliest component), or a draw with ``sample``. ``(block, scan)`` in
        ``ask`` is one scan's block; what ``given`` holds in its place is not read, so
        ``[("scan", 2)]`` is the third image from the first two and the settings of all.
        """
        if repeated := sorted({a for a in ask if isinstance(a, str)} & set(given)):
            raise ValueError(f"blocks {repeated} are both given and asked for")
        coded, scans = self._coded(given), self._scans(given)
        asked = [one for a in ask for one in (instances_of([a], scans) if isinstance(a, str) else [a])]
        if unknown := set(asked) - set(instances_of(list(BLOCKS), scans)):
            raise ValueError(f"{sorted(unknown)} are not blocks of a session of {scans} scans")
        if len(set(asked)) < len(asked):
            raise ValueError(f"a block is asked for twice in {list(ask)}")
        coded = {one: value for one, value in coded.items() if one not in asked}
        if not coded:
            raise ValueError("generate needs at least one given block")
        held = [self._content(coded, one) for one in coded]
        # As in training: a block reads itself and those before it.
        rank = self._ranks(held)
        _, cache = self.decoder(torch.cat(held, dim=1), rank[None] <= rank[:, None])
        answered: torch.Tensor | None = None  # read together with the next question
        answers: dict[str, list[dict[str, torch.Tensor]]] = {}
        for one in asked:
            name = one[0]
            question = self._query(coded, one, coded)
            read, cache = self._ask(question, answered, cache)
            parts = self.heads[name](read, self.grid)
            code = self.heads[name].choose(parts, sample, generator)
            coded[one] = (code, torch.ones_like(code))
            answered = self._content(coded, one)
            answers.setdefault(name, []).append(parts | {"value": BLOCKS[name].decode(code)})
        return self._by_block(answers)

    def _ask(
        self, question: torch.Tensor, answered: torch.Tensor | None, cache: Cache
    ) -> tuple[torch.Tensor, Cache]:
        """The output at ``question``, and the cache with ``answered`` but without the question."""
        if answered is None:
            return self.decoder(question, None, cache)[0], cache
        new, held = answered.shape[1], cache[0][0].shape[2]
        size = new + question.shape[1]
        mask = torch.ones(size, held + size, dtype=torch.bool, device=question.device)
        mask[:new, held + new :] = False
        out, grown = self.decoder(torch.cat([answered, question], dim=1), mask, cache)
        kept = [(k[:, :, : held + new], v[:, :, : held + new]) for k, v in grown]
        return out[:, new:], kept

    @staticmethod
    def _by_block(rows: Mapping[str, list[dict[str, torch.Tensor]]]) -> dict:
        """The scans of each block side by side, in dimension 1."""
        return {
            name: {key: torch.stack([row[key] for row in scans], dim=1) for key in scans[0]}
            for name, scans in rows.items()
        }

    # -- tokens -----------------------------------------------------------------------------------

    @staticmethod
    def _ranks(held: Sequence[torch.Tensor]) -> torch.Tensor:
        """The place of each token's block in the sequence."""
        sizes = torch.tensor([tokens.shape[1] for tokens in held])
        ranks = torch.repeat_interleave(torch.arange(len(held)), sizes)
        return ranks.to(held[0].device, non_blocking=True)

    def _scans(self, blocks: Blocks) -> int:
        counts = {v.shape[1] for name, (v, _) in blocks.items() if BLOCKS[name].per_scan}
        if len(counts) > 1 or max(counts, default=1) > self.num_scans:
            raise ValueError(f"scans per block {counts}: one count, at most {self.num_scans}")
        return counts.pop() if counts else self.num_scans

    def _coded(self, blocks: Blocks) -> Coded:
        """The blocks in the model's units, zero where unknown, in the order of ``BLOCKS``."""
        out: Coded = {}
        for name, at in instances_of(list(blocks), self._scans(blocks)):
            value, known = (part[:, at] for part in blocks[name])
            if value.shape[1] != self.channels[name]:
                raise ValueError(f"{name}: {value.shape[1]} channels, not {self.channels[name]}")
            known = known.to(value.dtype).expand_as(value)
            out[name, at] = (BLOCKS[name].encode(value) * known, known)
        return out

    def _tag(self, one: Instance, table: torch.Tensor) -> torch.Tensor:
        name, at = one
        tag = table[list(BLOCKS).index(name)]
        if BLOCKS[name].per_scan:
            tag = tag + self.scan[at]
        return tag + self.place if BLOCKS[name].kind == "image" else tag[None]

    def _content(self, coded: Coded, one: Instance) -> torch.Tensor:
        return self.embed[one[0]](*coded[one]) + self._tag(one, self.hold)

    def _query(self, coded: Coded, one: Instance, read: Collection[Instance]) -> torch.Tensor:
        """The tokens that ask for ``one`` after the blocks ``read``."""
        name, at = one
        question = self._tag(one, self.ask)
        out = question.expand(len(next(iter(coded.values()))[0]), -1, -1)
        needs = [("object", 0), ("settings", at)]
        if self.signal_prior and name in ("scan", "clean") and all(n in read for n in needs):
            out = out + self.prior(*self._signal(*(coded[n] for n in needs)))
        return out

    @staticmethod
    def _signal(
        maps: tuple[torch.Tensor, torch.Tensor], settings: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The magnitude the signal formulas give, and where the maps are known; unknown everywhere
        for a scan that no formula describes."""
        t1, t2, pd, adc = BLOCKS["object"].decode(maps[0]).split(1, dim=1)
        row = BLOCKS["settings"].decode(settings[0])
        params = row[:, _TIMING].clamp_min(row.new_tensor([1e-3, 0.0, 0.0, 0.0])) * 1e3
        signal = contrast_signal(
            {"t1_ms": t1, "t2_ms": t2, "pd": pd, "adc": adc}, ["fast_spin_echo"], params[:, None]
        )
        told = settings[1][:, [*_TIMING, _FORMULA]].amin(1) * (row[:, _FORMULA] > 0.5)
        held = maps[1].amin(1, keepdim=True) * told[:, None, None, None]
        return signal * held, held
