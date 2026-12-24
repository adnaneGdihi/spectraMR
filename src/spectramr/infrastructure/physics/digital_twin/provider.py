"""One digital twin per in-plane size, built by one factory and held by one provider.

The twin's markers and the fields of its size-bound stages are drawn on the grid of its
``im_size``, so a twin serves one in-plane size. The provider follows the data instead of
a declared size: a call runs the twin of the input's ``shape[-2:]``, building it the first
time that size is seen. Each size is a distinct twin built through the same factory, so
every twin of a run carries the same configuration.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from spectramr.core.acquired_extent import AcquiredRegion
from spectramr.infrastructure.physics.digital_twin.post_crop import CropWindow, draw_window
from spectramr.infrastructure.physics.digital_twin.regions import checked_region, pad_to, unpad
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from spectramr.infrastructure.physics.digital_twin.voxel_spacing import uniform_row

__all__ = ["KwargsTwinBuild", "TwinProvider", "in_plane_size"]

TwinBuild = Callable[[tuple[int, int]], DigitalTwinSimulator]
_Hold = Callable[[DigitalTwinSimulator], AbstractContextManager[Any]]

#: Twin reads laid on the image grid; after a call on a padded slice they are padded too.
_GRID_READS = frozenset(
    {"marker_mask", "last_b0_field", "last_pe_shift_field", "last_elastic_displacement_px"}
)
_OWN = frozenset({"twins", "_ran", "_build", "_holds", "_padded", "_window"})

#: Buffers a pre-provider checkpoint stored for the one twin it held; each is a
#: deterministic function of the twin's configuration and size.
_LEGACY_TWIN_BUFFERS = ("embedder.marker_template", "embedder.marker_mask")


def in_plane_size(x: torch.Tensor) -> tuple[int, int]:
    """The ``(H, W)`` a twin must be built at to carry ``x`` (its last two dims)."""
    if x.dim() < 2:
        raise ValueError(
            f"a twin input needs at least two spatial dims, got shape {tuple(x.shape)}"
        )
    return int(x.shape[-2]), int(x.shape[-1])


def _key(size: tuple[int, int]) -> str:
    return f"{int(size[0])}x{int(size[1])}"


def _device_of(module: nn.Module) -> torch.device | None:
    for tensor in (*module.parameters(), *module.buffers()):
        return tensor.device
    return None


class TwinProvider(nn.Module):
    """A ``DigitalTwinSimulator`` stand-in that follows the in-plane size of its input.

    A call dispatches to the twin of the input's in-plane size. Attribute reads that the
    provider does not define go to the twin that ran last, or, before any call, to the twin
    of ``size``; ``marker_mask`` and the ``last_*`` fields therefore describe the call that
    produced them. ``at_severity``, ``at_acceleration`` and ``isolated`` hold every twin,
    including one built while they are held.

    Args:
        build: Returns the twin for one ``(H, W)``. It must be picklable when the provider
            runs inside a data-loader worker.
        size: Builds this size at construction, as the strategies did before; ``None``
            builds on the first call.
    """

    def __init__(self, build: TwinBuild, *, size: tuple[int, int] | None = None) -> None:
        super().__init__()
        self._build = build
        self.twins = nn.ModuleDict()
        self._ran: str | None = None
        self._holds: list[tuple[_Hold, ExitStack]] = []
        self._padded: AcquiredRegion | None = None
        self._window: CropWindow | None = None
        self._register_load_state_dict_pre_hook(self._absorb_legacy_twin_state)
        if size is not None:
            self.for_size(size)
            self._ran = _key(size)

    def for_size(self, size: tuple[int, int]) -> DigitalTwinSimulator:
        """The twin of ``size``, built on first request and kept for the run."""
        size = (int(size[0]), int(size[1]))
        key = _key(size)
        if key in self.twins:
            return self.twins[key]  # type: ignore[return-value]
        twin = self._build(size)
        if tuple(twin.im_size) != size:
            raise ValueError(
                f"twin factory returned im_size={tuple(twin.im_size)} for a request of {size}"
            )
        device = next((d for t in self.twins.values() if (d := _device_of(t)) is not None), None)
        if device is not None:
            twin = twin.to(device)
        for enter, stack in self._holds:
            stack.enter_context(enter(twin))
        self.twins[key] = twin
        return twin

    @property
    def ran(self) -> DigitalTwinSimulator:
        """The twin that ran last; before any call, the twin built at construction."""
        if self._ran is None:
            # RuntimeError, not AttributeError: getattr(provider, name, default) must not
            # turn "no twin yet" into a silent default.
            raise RuntimeError(
                "TwinProvider has run no twin yet and was built without a size, so there is "
                "no twin to read; call it on an input first."
            )
        return self.twins[self._ran]  # type: ignore[return-value]

    def forward(
        self,
        clean_anatomy: torch.Tensor,
        *args: Any,
        acquired: AcquiredRegion | Sequence[AcquiredRegion] | None = None,
        crop: tuple[int, int] | None = None,
        voxel_spacing_mm: torch.Tensor | None = None,
        native_matrix: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the twin of the acquisition in ``clean_anatomy``.

        ``voxel_spacing_mm`` and ``native_matrix`` are the loader's ``(B, 2)`` stamps (one
        value per batch); the twin reads its millimetre and Hz knobs at them.

        ``acquired`` says where the acquisition sits in the input, one region or one per
        sample (``core.acquired_extent``). A whole acquisition runs as is; a zero-padded one
        runs at its native size and the outputs are padded back; a crop or a window raises.
        ``None`` takes the input as the acquisition, for callers that hold no loader batch.

        ``crop`` cuts every output, and the grid reads, to one window drawn per call: the
        post-twin patch. :meth:`crop_like` cuts the caller's own slice-grid tensors to it.
        """
        size = in_plane_size(clean_anatomy)
        if crop is not None and tuple(crop) != size:
            # Every twin of the provider shares one configuration; any of them answers.
            twin = next(iter(self.twins.values()), None) or self.for_size(size)
            if getattr(twin, "enable_undersampling", False):
                raise ValueError(
                    "a post-twin crop of an undersampling twin: its k-space mask and data "
                    "consistency hold on the whole slice, not on a window of it; set "
                    "data.sampling.patch_size to the slice for this arm"
                )
        frame = (
            None if voxel_spacing_mm is None else uniform_row(voxel_spacing_mm, "voxel_spacing_mm"),
            None if native_matrix is None else uniform_row(native_matrix, "native_matrix"),
        )
        out = self._run(clean_anatomy, args, acquired, kwargs, frame)
        # Drawn after the twin, so a cropped call leaves the twin's own draws unchanged.
        self._window = window = None if crop is None else draw_window(size, crop)
        if window is None:
            return out
        return tuple(window.apply(t) for t in out)  # type: ignore[return-value]

    def crop_like(self, value: torch.Tensor) -> torch.Tensor:
        """``value`` cut to the last call's post-twin window (unchanged without one)."""
        return value if self._window is None else self._window.apply(value)

    def _run(
        self,
        clean_anatomy: torch.Tensor,
        args: tuple[Any, ...],
        acquired: AcquiredRegion | Sequence[AcquiredRegion] | None,
        kwargs: dict[str, Any],
        frame: tuple[tuple[float, float] | None, tuple[float, float] | None],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        size = in_plane_size(clean_anatomy)
        region = checked_region(acquired, size)
        spacing, native = frame
        native = None if native is None else (int(native[0]), int(native[1]))
        if region is None or region.is_whole_input:
            self._padded = None
            twin = self.for_size(size)
            twin.use_acquisition(spacing, native)
            self._ran = _key(size)
            return twin(clean_anatomy, *args, **kwargs)
        twin = self.for_size(region.size)
        twin.use_acquisition(spacing, native)
        if getattr(twin, "enable_undersampling", False):
            raise ValueError(
                f"the twin undersamples k-space on the native {region.size} grid, which is not "
                f"the k-space of the padded {size} input; serve slices of at least "
                "data.sampling.patch_size for an undersampling twin"
            )
        native = [unpad(a, region) for a in (clean_anatomy, *args)]
        out = twin(*native, **{k: unpad(v, region) for k, v in kwargs.items()})
        self._ran, self._padded = _key(region.size), region
        return tuple(pad_to(t, region) for t in out)  # type: ignore[return-value]

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name.startswith("__") or name in _OWN:
                raise
            value = getattr(self.ran, name)
            if name not in _GRID_READS or not torch.is_tensor(value):
                return value
            if self._padded is not None:
                value = pad_to(value, self._padded)
            return value if self._window is None else self._window.apply(value)

    @contextmanager
    def _hold(self, enter: _Hold) -> Iterator[None]:
        with ExitStack() as stack:
            for twin in self.twins.values():
                stack.enter_context(enter(twin))  # type: ignore[arg-type]
            entry = (enter, stack)
            self._holds.append(entry)
            try:
                yield
            finally:
                self._holds.remove(entry)

    def at_severity(self, levels: Any) -> AbstractContextManager[None]:
        """Hold every twin at ``levels`` (see ``DigitalTwinSimulator.at_severity``)."""
        return self._hold(lambda twin: twin.at_severity(levels))

    def at_acceleration(self, acceleration: float) -> AbstractContextManager[None]:
        """Hold every twin at ``acceleration`` (see ``DigitalTwinSimulator.at_acceleration``)."""
        return self._hold(lambda twin: twin.at_acceleration(acceleration))

    def at_theta(self, draw: Any) -> AbstractContextManager[None]:
        """Hold every twin at one theta-prior draw (see ``theta_prior.at_theta``)."""
        from spectramr.infrastructure.physics.digital_twin.theta_prior import at_theta

        return at_theta(self, draw)

    def isolated(self, axis: str) -> AbstractContextManager[None]:
        """Isolate ``axis`` on every twin (see ``DigitalTwinSimulator.isolated``)."""
        return self._hold(lambda twin: twin.isolated(axis))

    def _absorb_legacy_twin_state(
        self, state_dict: dict[str, Any], prefix: str, *_args: Any, **_kwargs: Any
    ) -> None:
        # A checkpoint from before the provider held its one twin's buffers at the
        # simulator's own prefix. They are rebuilt from the configuration, so they are
        # checked against the rebuild and dropped; a mismatch means another configuration.
        for name in _LEGACY_TWIN_BUFFERS:
            stored = state_dict.get(prefix + name)
            if stored is None:
                continue
            twin = self.for_size(in_plane_size(stored))
            rebuilt = twin.get_buffer(name)
            if stored.shape != rebuilt.shape or not torch.equal(stored.to(rebuilt), rebuilt):
                raise ValueError(
                    f"checkpoint {prefix + name} does not match the twin this configuration "
                    f"builds at {in_plane_size(stored)}; the checkpoint's twin was configured "
                    "differently"
                )
            del state_dict[prefix + name]


@dataclass(frozen=True)
class KwargsTwinBuild:
    """The twin factory of a model's ``digital_twin_kwargs``: those kwargs at a requested size."""

    kwargs: Mapping[str, Any]

    def __call__(self, size: tuple[int, int]) -> DigitalTwinSimulator:
        return DigitalTwinSimulator(**{**self.kwargs, "im_size": size})
