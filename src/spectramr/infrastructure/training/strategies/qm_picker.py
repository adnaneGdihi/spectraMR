"""The chain of one volume, picked by name, and the optional contrast step before the pick."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch

from spectramr.core import native_extension
from spectramr.infrastructure.physics.chain_fitter import fit_chain
from spectramr.infrastructure.physics.quality_descriptors import (
    measure_attributes,
    normalise_intensity,
)
from spectramr.infrastructure.physics.quality_env import (
    QualityEnv,
    chain_links,
    range_records,
)
from spectramr.infrastructure.physics.severity_local import LocalSeverity

from .qm_learned import people_of

__all__ = ["PICKERS", "ChainPicker", "build_picker", "contrast_volumes"]

Pick = Callable[[torch.Tensor], Any]


def _search(qm: Any, target: Mapping[str, float], seed: int) -> tuple[Pick, Any]:
    def pick(volume: torch.Tensor) -> Any:
        return fit_chain(
            normalise_intensity(volume, qm.intensity_percentile),
            axes=list(qm.axes), target=target, attributes=list(qm.target.attributes),
            seed=seed, max_evals=int(qm.max_evals), method=str(qm.method), gate=False,
        ).chain  # fmt: skip

    return pick, None


def _learned(qm: Any, target: Mapping[str, float], seed: int) -> tuple[Pick, Any]:
    from spectramr.infrastructure.checkpointing.frozen import load_frozen
    from spectramr.models.generators.degradation_policy import DegradationPolicyNet

    cfg = qm.picker
    attributes = list(qm.target.attributes)
    net = DegradationPolicyNet(
        axes=list(qm.axes), attributes=attributes, hidden=cfg.hidden,
        method="regression" if cfg.name == "regression" else "policy_gradient",
        intensity_percentile=qm.intensity_percentile,
        severity_axes=range_records(cfg.severity_axes),
    )  # fmt: skip
    weights = load_frozen(
        net, Path(cfg.checkpoint), "generator", torch.device("cpu"),
        training_people=cfg.training_people, sha256=cfg.sha256,
    )  # fmt: skip
    wanted = torch.tensor([target[k] for k in attributes])
    ranges = {k: LocalSeverity.resolve(k, v) for k, v in cfg.severity_axes.items()}
    lib = native_extension.extension_submodule("chain picker", "degradation_chain")

    def pick(volume: torch.Tensor) -> Any:
        values = measure_attributes(
            normalise_intensity(volume, qm.intensity_percentile), attributes=attributes
        )
        source = torch.tensor([values[k] for k in attributes])
        with torch.no_grad():
            heads = net.heads(net(QualityEnv.state(source[None], wanted[None])))
        on = (cast(torch.Tensor, heads.on.probs)[0] > 0.5).tolist()
        strength = heads.strength.mean[0].tolist()
        links = chain_links(list(qm.axes), on, strength, ranges)
        return lib.DegradationChain(links) if links else None

    return pick, weights


PICKERS = {"search": _search, "regression": _learned, "policy": _learned}


class ChainPicker:
    """``picker(volume [S, H, W]) -> chain`` (``None``: nothing to apply), with what it stamps."""

    def __init__(self, qm: Any, target: Mapping[str, float], seed: int) -> None:
        name = qm.picker.name
        self._pick, self._frozen = PICKERS[name](qm, target, seed)
        weights = self._frozen
        extra = {} if weights is None else {"status": "SIMULATED", "weights": weights.stamp()}
        self.picks: dict[str, list[dict[str, Any]]] = {}
        self.stamp: dict[str, Any] = {"picker": {"name": name, **extra}}
        if qm.contrast_step is not None:
            self.stamp["contrast_step"] = qm.contrast_step.model_dump() | {"status": "SIMULATED"}

    def __call__(self, volume: torch.Tensor, stem: str) -> Any:
        chain = self._pick(volume)
        links = [] if chain is None else chain.links
        self.picks[stem] = [
            {"axis": x.axis, "theta": float(x.theta)}
            | ({"options": dict(x.options)} if x.options else {})
            for x in links
        ]
        return chain

    def refuse_volumes(
        self, paths: Sequence[Sequence[str] | None], manifests: Sequence[str | None]
    ) -> None:
        """Raise unless the people behind ``paths`` are all named and none trained the weights."""
        if self._frozen is not None and self._frozen.people is not None:
            self.refuse_people(people_of(paths, manifests))

    def refuse_people(self, people: Sequence[str]) -> None:
        if self._frozen is not None:
            self._frozen.refuse_people(people, use="run")


def build_picker(qm: Any, target: Mapping[str, float], *, seed: int) -> ChainPicker | None:
    """``None`` for ``fixed``: every volume takes the cohort's fitted chain."""
    return None if qm.picker.name == "fixed" else ChainPicker(qm, target, seed)


def contrast_volumes(
    step: Any, *, seed: int, device: torch.device
) -> Iterator[tuple[str, str, torch.Tensor, torch.Tensor, tuple[float, float, float], str]]:
    """``(stem, person, input, clean, spacing, split)`` of the converter without noise or warp."""
    from spectramr.data.low_field_volumes import Person, head_grid, read_person
    from spectramr.infrastructure.physics.low_field.convert import (
        LowFieldOptions,
        convert_to_low_field,
    )
    from spectramr.infrastructure.physics.low_field.protocols import low_field_protocol

    protocol = low_field_protocol(step.protocol)
    base = Path(step.people).parent
    options = LowFieldOptions(noise_scale=0.0, displacement="none")
    for row in json.loads(Path(step.people).read_text()):
        paths = {k: base / row[k] for k in ("t1w", "t2w", "labels")}
        person = Person(row["name"], split=row.get("split", "train"), **paths)
        inputs = read_person(person, device)
        made = convert_to_low_field(
            inputs, protocol, step.contrast, head_grid(inputs, protocol),
            options=options, seed=seed,
        )  # fmt: skip
        yield (
            f"{person.name}_{step.contrast}", person.name, made["low_field"].cpu(),
            made["target"].cpu(), protocol.spacing_mm, person.split,
        )  # fmt: skip
