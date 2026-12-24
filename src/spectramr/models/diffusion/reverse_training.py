"""The training forward through the sampler's own per-call operators (train equals sample).

An arm whose ``cold_mri`` reverse loop applies a decay envelope, a projection or the
fitted-decay trust trains under the same operators: the generator's forward hands its
estimate to :func:`~spectramr.models.diffusion.reverse_hooks.call_operators` on a sampler
built from the same kwargs as :meth:`sample`'s, with every inference-only operator switched
off (``reverse_operators.training_overrides``). So the order DC/trust -> projection -> decay
divisor -> clamp has one owner, and training runs exactly what the first reverse call runs.

The host runs with ``integrity_check: off`` and ``in_training``: its invariant checks and
shape refusals would sync the host every step, and the sampler re-verifies the same operators
on validation. Gradients: data consistency, the trust blend and the SPIRiT projection are
linear in the estimate; the decay divisor passes the RMS gradient where it binds and is the
identity elsewhere; the clamp passes no magnitude gradient where it binds; joint TV is
passed straight through, its correction being a constant to the gradient. The envelope fit,
the trust power and the SPIRiT kernels are read off the measurement, which carries none.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any

from spectramr.infrastructure.physics.dc_mask import target_channels
from spectramr.models.blocks.kspace_geometry_encoding import model_consumes_acquired_plane
from spectramr.models.diffusion.reverse_hooks import call_operators, prepare_reverse
from spectramr.models.diffusion.reverse_operators import (
    ALWAYS_TRAINED,
    engaged_operators,
    trained_operators,
    training_overrides,
)

if TYPE_CHECKING:
    from torch import Tensor

#: The reverse loops' clamp epsilon.
_EPS = 1e-8
#: The checks the training host leaves to validation (see the module docstring).
_HOST_CHECKS_OFF: dict[str, Any] = {"integrity_check": "off"}


def operators_in_training(generator: Any) -> frozenset[str]:
    """The engaged operators beyond data consistency the training forward runs per call.

    Empty unless the generator was built with ``train_reverse_operators`` and samples with
    ``cold_mri``, the one sampler the reverse physics reaches.
    """
    if not generator._train_reverse_operators or generator._sampler_name != "cold_mri":
        return frozenset()
    engaged = engaged_operators(
        generator._reverse_physics, str(generator._dc_method), generator._sampler_sigma
    )
    return (engaged & trained_operators()) - ALWAYS_TRAINED


def training_reads_acquired(model: Any) -> bool:
    """Whether ``model``'s forward reads ``acquired=``: its geometry planes or its operators do.

    The sampler drops never-acquired lines whatever the backbone, so a generator that trains
    its operators needs the plane even with ``kspace_geometry_planes: []``.
    """
    inner = getattr(model, "module", model)
    return model_consumes_acquired_plane(inner) or (
        hasattr(inner, "_train_reverse_operators") and bool(operators_in_training(inner))
    )


def refuse_divergent_training(generator: Any) -> None:
    """Raise when the training forward's own DC tail would differ from the sampler's call."""
    ratio = generator._output_kspace_clip_ratio
    if ratio is not None and ratio != generator._reverse_clip_ratio:
        raise ValueError(
            f"output_kspace_clip_ratio={ratio:g} differs from reverse_clip_ratio="
            f"{generator._reverse_clip_ratio:g}, but the training forward runs the sampler's "
            f"operators {sorted(operators_in_training(generator))} and its clamp, which reads "
            "reverse_clip_ratio. Make them equal or drop output_kspace_clip_ratio."
        )
    if generator._dc_passthrough_size is not None:
        raise ValueError(
            "dc_passthrough_center_size runs after the whole reverse loop but between DC and "
            "the clamp in training, so it cannot share the per-call operator order. Remove it."
        )


class _HostCache:
    """The training host of one generator, kept out of nn.Module registration and out of copies.

    A host holds its generator as ``self.model``; registering it back would be a module cycle
    in ``state_dict()``. A copy or pickle starts empty, so it builds a host bound to itself.
    ``owner`` is a weak reference to the generator that created the cache: ``DataParallel``
    replicas copy ``__dict__`` shallowly and would otherwise share one cache.
    """

    def __init__(self, owner: Any = None) -> None:
        self.owner = None if owner is None else weakref.ref(owner)
        self.key: tuple | None = None
        self.host: Any = None

    def __deepcopy__(self, memo: dict) -> _HostCache:
        return _HostCache()

    def __reduce__(self) -> tuple:
        return (_HostCache, ())


def _training_host(generator: Any, host_kwargs: dict[str, Any]) -> Any:
    """The generator's cached host, rebuilt when any fixed kwarg changed or it is bound elsewhere."""
    from spectramr.models.diffusion.samplers import get_sampler

    noise = host_kwargs.pop("measurement_noise_sigma", None)
    fixed = {k: v for k, v in host_kwargs.items() if k != "model"}
    key = (*sorted(fixed.items()), ("kspace_process", id(generator.kspace_process)))
    cache = generator.__dict__.get("_reverse_training_host")
    if cache is None or cache.owner is None or cache.owner() is not generator:
        cache = generator.__dict__["_reverse_training_host"] = _HostCache(generator)
    host = cache.host
    if host is None or cache.key != key or host.model is not generator:
        host = cache.host = get_sampler("cold_mri", **host_kwargs).diffusion
        cache.key = key
    host._measurement_noise_sigma = noise
    # Both accumulate across calls and are reset only by ``sample()``, which training never runs.
    host.last_clip_bind_fraction = None
    host.last_projection_rejected = None
    return host


def train_through_call_operators(generator: Any, x_out: Tensor, kwargs: dict) -> Tensor:
    """``x_out`` through the per-call operators of the first reverse call, with gradient."""
    refuse_divergent_training(generator)
    measured, mask = kwargs.get("kspace_measured"), kwargs.get("mask")
    if measured is None or mask is None or x_out.dim() != 4 or x_out.is_complex():
        raise ValueError(
            "the training forward runs the sampler's per-call operators on a real-interleaved "
            f"[B, C, H, W] estimate with kspace_measured and mask; got {tuple(x_out.shape)}, "
            f"kspace_measured={'absent' if measured is None else tuple(measured.shape)}, "
            f"mask={'absent' if mask is None else tuple(mask.shape)}."
        )
    measured = target_channels(measured, x_out.shape[1])
    mask = target_channels(mask, x_out.shape[1])
    # As ``denoise`` does on each reverse call: no energy enters from never-acquired lines.
    acquired = kwargs.get("acquired")
    if acquired is not None:
        acquired = acquired.to(device=x_out.device, dtype=x_out.dtype)
        x_out = x_out * acquired
    host_kwargs = generator._sampler_kwargs(
        "cold_mri", generator._sampling_steps, kwargs.get("measurement_noise_sigma"), x_out.shape[0]
    )
    host_kwargs.update(training_overrides())
    host_kwargs.update(_HOST_CHECKS_OFF)
    host = _training_host(generator, host_kwargs)
    obs = host._observed_support(measured, mask, _EPS)
    ctx = prepare_reverse(
        host, measured, obs, eps=_EPS, in_training=True, acquired=acquired
    )
    out = call_operators(host, x_out, measured, obs, ctx, _EPS, step=0, where="training forward")
    if generator.training:
        generator.last_clip_stats = host.last_call_clip_stats
    return out


__all__ = [
    "operators_in_training",
    "refuse_divergent_training",
    "train_through_call_operators",
    "training_reads_acquired",
]
