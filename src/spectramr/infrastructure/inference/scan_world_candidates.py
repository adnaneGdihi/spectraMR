"""What a scan world model proposes for a measured session: the tissue, the fields and, where they are
asked for, the settings of its scans. Each proposal is an object that can be scanned again and compared
with the k-space (``pipelines/fit_scanner.py``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from spectramr.core.scan_blocks import SETTINGS, setting_column
from spectramr.core.seeding import generator_from_seed
from spectramr.infrastructure.training.strategies.scan_world_batch import session_blocks

__all__ = ["Candidate", "scan_world_candidates"]

#: Below these a drawn inversion time (s) or b value (ms/um^2) means none: the network never draws 0.
_NONE_BELOW = {"ti_s": 0.02, "b_ms_um2": 0.05}


@dataclass(frozen=True)
class Candidate:
    """``maps`` ``[H, W]`` by name: ``t1_ms``, ``t2_ms``, ``pd``, ``adc``, ``b0_hz``, ``b1``. ``settings``
    ``[scans, 13]`` in the columns of ``core.scan_blocks.SETTINGS``, None where they were given."""

    maps: Mapping[str, torch.Tensor]
    settings: torch.Tensor | None


def _repeated(blocks: Mapping[str, Any], count: int) -> dict[str, Any]:
    return {n: tuple(part.expand(count, *part.shape[1:]) for part in b) for n, b in blocks.items()}


def _without_traces(settings: torch.Tensor) -> torch.Tensor:
    for name, least in _NONE_BELOW.items():
        drawn = settings[..., setting_column(name)]
        drawn.masked_fill_(drawn < least, 0.0)
    return settings


def scan_world_candidates(
    model: torch.nn.Module, batch: Any, device: torch.device, *, draws: int = 0, seed: int = 0
) -> list[Candidate]:
    """One candidate with the settings the batch states, or ``draws`` of them whose settings are drawn from
    what the model reads off the images.

    The settings are drawn, since several can explain one image. The maps are the centre of the answer to
    those settings: a draw of each pixel apart would be noise and no patient.
    """
    given = session_blocks(batch, ["scan", "coils"], device)
    if len(given["scan"][0]) != 1:
        raise ValueError("the candidates of one slice at a time")
    settings = None
    with torch.no_grad():
        if draws:
            gen = generator_from_seed(seed, device)
            given = _repeated(given, draws)
            settings = model.generate(given, ["settings"], sample=True, generator=gen)["settings"]
            settings = _without_traces(settings["value"])
            given["settings"] = (settings, torch.ones_like(settings))
        else:
            given |= session_blocks(batch, ["settings"], device)
        found = model.generate(given, ["object", "field"])
    tissue, field = (found[n]["value"][:, 0].float() for n in ("object", "field"))
    names = ("t1_ms", "t2_ms", "pd", "adc", "b0_hz", "b1")
    out = []
    for i, maps in enumerate(torch.cat([tissue, field], dim=1)):
        row = None if settings is None else settings[i].reshape(-1, len(SETTINGS))
        out.append(Candidate(dict(zip(names, maps, strict=True)), row))
    return out
