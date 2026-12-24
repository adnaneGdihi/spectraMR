"""Registry of weight-initialisation schemes for ``model.initialization.scheme``.

A scheme fills a CPU float32 buffer of a parameter's shape from the initialiser's own
generator; it never touches the global RNG. ``complex_pair`` fills the real and imaginary
parts of a complex layer jointly; without one, the initialiser draws each part with ``real``
and scales both by 1/sqrt(2), so E|w|^2 equals the real scheme's variance. Fans follow
``torch.nn.init``: a transposed conv's fan_in is ``out_channels/groups * prod(kernel)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from spectramr.config.schemas.initialization import InitializationConfigSchema

__all__ = [
    "INIT_SCHEME_REGISTRY",
    "InitScheme",
    "list_init_schemes",
    "register_init_scheme",
    "resolve_init_scheme",
    "scheme_gain",
]

RealFn = Callable[[Tensor, "InitializationConfigSchema", torch.Generator], None]
PairFn = Callable[[Tensor, Tensor, "InitializationConfigSchema", torch.Generator], None]


@dataclass(frozen=True)
class InitScheme:
    """One registered scheme: the config fields it reads and how it draws."""

    name: str
    reads: frozenset[str]
    real: RealFn | None
    complex_pair: PairFn | None = None


INIT_SCHEME_REGISTRY: dict[str, InitScheme] = {}

_GAIN = frozenset({"nonlinearity", "negative_slope"})
_LAYER = frozenset({"bias", "targets"})


def _add(scheme: InitScheme) -> None:
    existing = INIT_SCHEME_REGISTRY.get(scheme.name)
    if existing is not None and existing != scheme:
        raise ValueError(
            f"init scheme {scheme.name!r} is already registered to {existing!r}; "
            f"refusing to overwrite with {scheme!r}"
        )
    INIT_SCHEME_REGISTRY[scheme.name] = scheme


def register_init_scheme(
    name: str, *, reads: frozenset[str], complex_pair: PairFn | None = None
) -> Callable[[RealFn], RealFn]:
    """Register the decorated real-tensor function under ``name``."""

    def decorator(fn: RealFn) -> RealFn:
        _add(InitScheme(name, frozenset(reads), fn, complex_pair))
        return fn

    return decorator


def resolve_init_scheme(name: str) -> InitScheme:
    """The scheme registered as ``name``; ``KeyError`` lists the registered names."""
    if name not in INIT_SCHEME_REGISTRY:
        raise KeyError(
            f"init scheme {name!r} is not registered; registered: {sorted(INIT_SCHEME_REGISTRY)}"
        )
    return INIT_SCHEME_REGISTRY[name]


def list_init_schemes() -> tuple[str, ...]:
    """Registered scheme names, sorted."""
    return tuple(sorted(INIT_SCHEME_REGISTRY))


def scheme_gain(cfg: InitializationConfigSchema) -> float:
    """The one gain owner: ``nonlinearity`` + ``negative_slope`` through ``calculate_gain``."""
    if cfg.nonlinearity is None:
        raise ValueError(f"scheme {cfg.scheme!r} needs model.initialization.nonlinearity")
    param = cfg.negative_slope if cfg.nonlinearity == "leaky_relu" else None
    return float(nn.init.calculate_gain(cfg.nonlinearity, param))


def _fans(buf: Tensor) -> tuple[int, int]:
    fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(buf)
    return int(fan_in), int(fan_out)


def _kaiming_std(buf: Tensor, cfg: InitializationConfigSchema) -> float:
    fan_in, fan_out = _fans(buf)
    return scheme_gain(cfg) / math.sqrt(fan_in if cfg.mode == "fan_in" else fan_out)


def _xavier_std(buf: Tensor, cfg: InitializationConfigSchema) -> float:
    fan_in, fan_out = _fans(buf)
    return scheme_gain(cfg) * math.sqrt(2.0 / (fan_in + fan_out))


def _trunc_normal(buf: Tensor, std: float, g: torch.Generator) -> None:
    """N(0, std^2) truncated to the absolute [-2, 2] by inverse CDF, as ``trunc_normal_`` does."""
    lo = 0.5 * (1.0 + math.erf(-2.0 / std / math.sqrt(2.0)))
    hi = 0.5 * (1.0 + math.erf(2.0 / std / math.sqrt(2.0)))
    buf.uniform_(2.0 * lo - 1.0, 2.0 * hi - 1.0, generator=g)
    buf.erfinv_().mul_(std * math.sqrt(2.0)).clamp_(-2.0, 2.0)


def _orthogonal_basis(rows: int, cols: int, dtype: torch.dtype, g: torch.Generator) -> Tensor:
    """Orthonormal rows (rows <= cols) or columns, sign-corrected so the draw is Haar."""
    z = torch.randn(rows, cols, dtype=dtype, generator=g)
    if rows < cols:
        z = z.mH
    q, r = torch.linalg.qr(z)
    d = torch.diagonal(r)
    q = q * (d / d.abs().clamp_min(torch.finfo(torch.float32).tiny)).unsqueeze(0)
    return q.mH if rows < cols else q


def _trunc_normal_pair(re: Tensor, im: Tensor, cfg: InitializationConfigSchema, g) -> None:
    # `std` is the RMS of the complex weight, so each part gets std/sqrt(2), truncated at +-2.
    _trunc_normal(re, cfg.std / math.sqrt(2.0), g)
    _trunc_normal(im, cfg.std / math.sqrt(2.0), g)


def _orthogonal_pair(re: Tensor, im: Tensor, cfg: InitializationConfigSchema, g) -> None:
    rows = re.shape[0]
    q = _orthogonal_basis(rows, re.numel() // rows, torch.complex64, g) * scheme_gain(cfg)
    re.copy_(q.real.reshape(re.shape))
    im.copy_(q.imag.reshape(im.shape))


_add(InitScheme("default", frozenset(), None))


@register_init_scheme("kaiming_normal", reads=_GAIN | _LAYER | {"mode"})
def kaiming_normal(buf: Tensor, cfg: InitializationConfigSchema, g: torch.Generator) -> None:
    buf.normal_(0.0, _kaiming_std(buf, cfg), generator=g)


@register_init_scheme("kaiming_uniform", reads=_GAIN | _LAYER | {"mode"})
def kaiming_uniform(buf: Tensor, cfg: InitializationConfigSchema, g: torch.Generator) -> None:
    bound = math.sqrt(3.0) * _kaiming_std(buf, cfg)
    buf.uniform_(-bound, bound, generator=g)


@register_init_scheme("xavier_normal", reads=_GAIN | _LAYER)
def xavier_normal(buf: Tensor, cfg: InitializationConfigSchema, g: torch.Generator) -> None:
    buf.normal_(0.0, _xavier_std(buf, cfg), generator=g)


@register_init_scheme("xavier_uniform", reads=_GAIN | _LAYER)
def xavier_uniform(buf: Tensor, cfg: InitializationConfigSchema, g: torch.Generator) -> None:
    bound = math.sqrt(3.0) * _xavier_std(buf, cfg)
    buf.uniform_(-bound, bound, generator=g)


@register_init_scheme("orthogonal", reads=_GAIN | _LAYER, complex_pair=_orthogonal_pair)
def orthogonal(buf: Tensor, cfg: InitializationConfigSchema, g: torch.Generator) -> None:
    rows = buf.shape[0]
    q = _orthogonal_basis(rows, buf.numel() // rows, torch.float32, g)
    buf.copy_(q.reshape(buf.shape)).mul_(scheme_gain(cfg))


@register_init_scheme("trunc_normal", reads=_LAYER | {"std"}, complex_pair=_trunc_normal_pair)
def trunc_normal(buf: Tensor, cfg: InitializationConfigSchema, g: torch.Generator) -> None:
    _trunc_normal(buf, cfg.std, g)
