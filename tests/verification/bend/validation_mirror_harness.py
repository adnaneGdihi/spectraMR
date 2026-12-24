"""Cases and the live-code observer for test_bend_validation_mirrors_training.

Each case states its facts (the input's form, whether ``model.input_type`` reads k-space,
the model domain, whether the pre_model chain ends in k-space) rather than reading them
back through production, so a wrong production classification cannot move both sides.
The observer drives the real ``BaseTrainingStrategy.train_step`` up to ``apply_pre_model``
and the real ``validation_prepared_input``, and reads the outcome off the calls into
``KspaceMixin._prepare_model_input`` and the ``fft2c``/``ifft2c`` it makes.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from spectramr.config.schemas.adapters import AdaptersConfigSchema
from spectramr.infrastructure.training.strategies import base
from spectramr.infrastructure.training.strategies.mixins import kspace as ks
from spectramr.infrastructure.training.strategies.mixins import metrics_mixin as mm
from spectramr.infrastructure.training.strategies.mixins.kspace import KspaceMixin
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

#: The model's Prep constructors in declaration order.
OUTCOMES = ("AsLoaded", "Picked", "Kept", "ToKspace", "ToImage", "Refused")
REAL_PREPARE = KspaceMixin._prepare_model_input


def _rand(*shape: int) -> Callable[[], Any]:
    return lambda: torch.rand(*shape)


def _complex(*shape: int) -> Callable[[], Any]:
    return lambda: torch.complex(torch.rand(*shape), torch.rand(*shape))


#: Input builders with the form each is stated to have.
SHAPES: dict[str, tuple[Callable[[], Any], str]] = {
    "mapping": (lambda: {"input": torch.rand(1, 1, 8, 8)}, "Mapping"),
    "complex": (_complex(1, 1, 8, 8), "Complex"),
    "complex_four_coils": (_complex(1, 4, 8, 8), "Complex"),
    "stacked_one_coil": (_rand(1, 2, 8, 8), "Stacked"),
    "stacked_four_coils": (_rand(1, 8, 8, 8), "Stacked"),
    "one_channel": (_rand(1, 1, 8, 8), "Plain"),
    "three_channels": (_rand(1, 3, 8, 8), "Plain"),
    "three_dims": (_rand(1, 8, 8), "Plain"),
}
#: model.input_type as written, and whether it is stated to read k-space.
INPUT_TYPES: dict[Any, bool] = {
    None: False, "image": False, "kspace": True, "KSpace": True, "latent": False,
}  # fmt: skip
#: model.model_domain as written, and the model's MDom it is stated to be.
MODEL_DOMAINS: dict[Any, str] = {
    None: "Undeclared", "image": "Image", "kspace": "Kspace", "KSPACE": "Kspace",
    "complex": "Other",
}  # fmt: skip
#: pre_model chains, and whether each is stated to end in k-space.
BRIDGES: dict[str, tuple[list[dict] | None, bool]] = {
    "none": (None, False),
    "fft_bridge": ([{"name": "fft_image_to_kspace"}], True),
    "disabled_bridge": ([{"name": "fft_image_to_kspace", "enabled": False}], False),
    "image_bridge": ([{"name": "rss_coils_to_magnitude"}], False),
}
PHASES = ("Train", "Val")

Config = tuple[str, Any, Any, str]  # shape, input_type, model_domain, bridge


def strategy_classes() -> list[type]:
    """Every distinct class the live strategy table names, in a stable order."""
    seen: dict[str, type] = {}
    for path in TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values():
        module, _, name = path.rpartition(".")
        cls = getattr(importlib.import_module(module), name)
        seen[f"{cls.__module__}.{cls.__qualname__}"] = cls
    return [seen[k] for k in sorted(seen)]


def in_scope(cls: type, phase: str, cfg: Config) -> bool:
    """train_step reads ``.shape`` off an unprepared input, so a mapping that skips
    preparation raises there; that case is outside the law set (its Scope says so)."""
    return not (phase == "Train" and cfg[0] == "mapping" and not cls.prepares_model_input)


def facts(cls: type, phase: str, cfg: Config) -> tuple:
    shape, it, md, bridge = cfg
    return (
        bool(cls.prepares_model_input), phase, SHAPES[shape][1], INPUT_TYPES[it],
        MODEL_DOMAINS[md], BRIDGES[bridge][1],
    )  # fmt: skip


def config(cfg: Config) -> SimpleNamespace:
    _, it, md, bridge = cfg
    chain = BRIDGES[bridge][0]
    return SimpleNamespace(
        model=SimpleNamespace(
            model_type="configurable_unet", model_domain=md, input_type=it,
            in_channels=2, out_channels=2,
        ),
        adapters=None if chain is None else AdaptersConfigSchema(pre_model=chain),
        training=SimpleNamespace(strategy_class=None),
    )  # fmt: skip


def instance(cls: type, cfg: Config) -> Any:
    st = object.__new__(cls)
    st.config = config(cfg)
    st.adapter_chains = {}
    st.env = SimpleNamespace(discriminator=None, generator=nn.Conv2d(2, 2, 1), opt_g=None)
    st.device = torch.device("cpu")
    if cls._prepare_model_input is not REAL_PREPARE:
        # IB acquisition masks before the conversion; only the conversion is in scope.
        st._prepare_model_input = lambda data: KspaceMixin._prepare_model_input(st, data)
    return st


class _FedError(Exception):
    def __init__(self, x: Any) -> None:
        self.x = x


@contextmanager
def _recording(calls: dict[str, int], impl: Callable) -> Iterator[None]:
    saved = (KspaceMixin._prepare_model_input, ks.fft2c, ks.ifft2c, base.apply_pre_model)

    def count(key: str, fn: Callable) -> Callable:
        def wrapped(*a: Any, **k: Any) -> Any:
            calls[key] += 1
            return fn(*a, **k)

        return wrapped

    def fed(chains: Any, x: Any) -> Any:
        raise _FedError(x)

    KspaceMixin._prepare_model_input = count("prep", impl)
    ks.fft2c, ks.ifft2c = count("fft", saved[1]), count("ifft", saved[2])
    base.apply_pre_model = fed
    try:
        yield
    finally:
        KspaceMixin._prepare_model_input, ks.fft2c, ks.ifft2c, base.apply_pre_model = saved


def observe(cls: type, phase: str, cfg: Config, impl: Callable = REAL_PREPARE) -> str:
    """What the live code feeds the model in ``phase``, named by the model's Prep."""
    x = SHAPES[cfg[0]][0]()
    st = instance(cls, cfg)
    calls = {"prep": 0, "fft": 0, "ifft": 0}
    with _recording(calls, impl):
        try:
            if phase == "Train":
                base.BaseTrainingStrategy.train_step(st, (x, x), 0, input_batch=x, target_batch=x)
                return "unreached"
            out = mm.validation_prepared_input(st, x)
        except _FedError as fed:
            out = fed.x
        except ValueError as err:
            if calls["prep"] and ("pre_model declares" in str(err) or "model_domain" in str(err)):
                return "Refused"
            raise
    if not calls["prep"]:
        return "AsLoaded" if out is x else "changed_unprepared"
    if isinstance(x, dict):
        return "Picked" if out is x["input"] else "unpicked"
    conv = (calls["fft"] > 0, calls["ifft"] > 0)
    named = {(False, False): "Kept", (True, False): "ToKspace", (False, True): "ToImage"}
    out_ok = out is x if conv == (False, False) else out is not x
    return named.get(conv, "both") if out_ok else "inconsistent"


def bend_cases(rows: list[tuple]) -> str:
    """A cases.bend whose ``main`` lists the model's outcome code for each fact row."""
    shape = {
        "Mapping": "M.Mapping{}",
        **{f: f"M.Tensor{{M.{f}{{}}}}" for f in ("Complex", "Stacked", "Plain")},
    }
    mdom = {"Undeclared": "M.Undeclared{}", "Other": "M.Other{}",
            "Image": "M.Says{M.Image{}}", "Kspace": "M.Says{M.Kspace{}}"}  # fmt: skip

    def b(v: bool) -> str:
        return "True{}" if v else "False{}"

    calls = [
        f"code(M.decide({b(d)}, M.{p}{{}}, {shape[s]}, {b(it)}, {mdom[m]}, {b(br)}))"
        for d, p, s, it, m, br in rows
    ]
    arms = "".join(f"    case M.{c}{{}}:\n      {i}\n" for i, c in enumerate(OUTCOMES))
    return (
        "import Base\nimport ./model.bend as M\n\n"
        f"def code(r: M.Prep) -> U32:\n  match r:\n{arms}\n"
        "def main() -> List<U32>:\n  [" + ", ".join(calls) + "]\n"
    )
