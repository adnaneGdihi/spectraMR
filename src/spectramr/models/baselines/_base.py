"""Base contract for prior-method baseline adapters.

See ``TODO/backlog_baseline_replication_experiment_11.md`` for the
replication design. The base class is **deliberately thin**: it
captures only what every adapter must declare for provenance,
canonical-layout interop, and metric comparability — it does NOT
inherit from any specific paradigm class. Each adapter picks its
own forward / sampling implementation while routing loss + mask
generation through this repo's existing Strategy and physics SSOT.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

import torch
import torch.nn as nn

from spectramr.models.baselines._base_enums import (
    CoilHandling,
    FFTNorm,
    UpstreamLossFamily,
    ValidationMaskSource,
)
from spectramr.models.baselines._base_meta import _BaselineAdapterMeta


class BaselineAdapter(nn.Module, ABC, metaclass=_BaselineAdapterMeta):
    """Base contract for adapters that wrap an upstream baseline.

    Subclass requirements:

    1. Declare the class attributes ``REPO_NAME``, ``PAPER_REF``,
       ``PREFERRED_MASK_TYPE``, ``PREFERRED_FFT_NORM``, ``COIL_HANDLING``
       and ``UPSTREAM_LOSS_FAMILY``. A class-creation check refuses any
       left at the sentinel ``"<MUST_OVERRIDE>"`` — the CLAUDE.md
       pitfall #9 guard against silent fallbacks.
    2. Implement :meth:`forward` returning a tensor in this repo's
       canonical layout: ``[B, C, H, W]`` with complex dtype,
       ``fft2c``-centred when in k-space, and :meth:`training_loss`
       returning the objective the upstream's own step minimises.
    3. Optionally override :meth:`provenance` to return a dict that
       extends the default with adapter-specific keys (e.g., upstream
       commit SHA — collected by ``baseline_provenance`` in
       ``src/infrastructure/reporting/metadata.py``).

    The check in (1) applies to CONCRETE subclasses only: an abstract
    intermediate that still carries an ``@abstractmethod`` may leave the
    sentinels, which is why it hangs off :class:`_BaselineAdapterMeta`
    rather than ``__init_subclass__`` (#2157).
    """

    REPO_NAME: ClassVar[str] = "<MUST_OVERRIDE>"
    PAPER_REF: ClassVar[str] = "<MUST_OVERRIDE>"
    PREFERRED_MASK_TYPE: ClassVar[str] = "<MUST_OVERRIDE>"
    PREFERRED_FFT_NORM: ClassVar[FFTNorm] = FFTNorm.ORTHO
    COIL_HANDLING: ClassVar[CoilHandling] = CoilHandling.RSS
    #: The network the upstream method calls directly; the snapshot hooks record it as
    #: the model, since the authors' diffusion objects never go through ``forward``.
    SNAPSHOT_NETWORK: ClassVar[str] = "upstream"
    VALIDATION_MASK_SOURCE: ClassVar[ValidationMaskSource] = ValidationMaskSource.COHORT_LADDER

    _REQUIRED_OVERRIDES: ClassVar[tuple[str, ...]] = (
        "REPO_NAME",
        "PAPER_REF",
        "PREFERRED_MASK_TYPE",
    )

    @classmethod
    def _validate_concrete_declarations(cls) -> None:
        """Every declaration a CONCRETE adapter owes, checked at class creation.

        Driven by :class:`_BaselineAdapterMeta` rather than
        ``__init_subclass__``, which cannot yet tell an abstract intermediate
        from a finished adapter.
        """
        missing = [
            name for name in cls._REQUIRED_OVERRIDES if getattr(cls, name) == "<MUST_OVERRIDE>"
        ]
        if missing:
            raise TypeError(
                f"BaselineAdapter subclass {cls.__name__} must override class "
                f"attribute(s) {missing}. Silent fallbacks are forbidden."
            )
        cls._reject_unresolvable_mask_type()
        cls._reject_unknown_loss_family()
        if str(cls.VALIDATION_MASK_SOURCE) not in {m.value for m in ValidationMaskSource}:
            raise TypeError(
                f"BaselineAdapter subclass {cls.__name__} declares "
                f"VALIDATION_MASK_SOURCE={cls.VALIDATION_MASK_SOURCE!r}; expected one of "
                f"{sorted(m.value for m in ValidationMaskSource)}."
            )

    @classmethod
    def _reject_unknown_loss_family(cls) -> None:
        """The declared objective must be one the strategy can check an arm against."""
        family = getattr(cls, "UPSTREAM_LOSS_FAMILY", None)
        if family is None or str(family) not in {m.value for m in UpstreamLossFamily}:
            raise TypeError(
                f"BaselineAdapter subclass {cls.__name__} declares "
                f"UPSTREAM_LOSS_FAMILY={family!r}. Declare the objective the "
                f"upstream's own training step minimises, one of: "
                f"{sorted(m.value for m in UpstreamLossFamily)}"
            )

    @classmethod
    def _reject_unresolvable_mask_type(cls) -> None:
        """A convention the framework cannot resolve is worse than an absent one.

        ``gaussian_density`` was declared by two adapters and names neither an
        accelerator nor a ``MaskType`` -- so the attribute read as a checked
        convention while resolving to nothing (#2087). Both vocabularies are
        legal: the accelerator registry drives the timestep ladder, ``MaskType``
        covers the static path, and FDB's peripheral-to-central mask exists only
        on the latter.

        Imported inside the method rather than at module scope to keep
        class-definition time free of a models -> infrastructure import edge;
        the dependency itself is allowed (the ``infrastructure.physics``
        carve-out, non-negotiable 5).
        """
        from spectramr.infrastructure.physics.sampling import MaskType
        from spectramr.infrastructure.physics.sampling_registry import (
            SamplingPatternRegistry,
        )

        known = set(SamplingPatternRegistry.list_accepted()) | {m.value for m in MaskType}
        if cls.PREFERRED_MASK_TYPE not in known:
            raise TypeError(
                f"BaselineAdapter subclass {cls.__name__} declares "
                f"PREFERRED_MASK_TYPE={cls.PREFERRED_MASK_TYPE!r}, which names no "
                f"registered accelerator and no MaskType. Declare one of: "
                f"{sorted(known)}"
            )

    @abstractmethod
    def training_loss(
        self,
        x_0: torch.Tensor,
        batch: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run the AUTHORS' training step and return their loss.

        This is the seam that separates a reproduction from an architecture
        comparison. ``forward`` wraps the upstream *network*; this wraps the
        upstream *method* -- its degradation schedule, its timestep sampling and
        its objective -- by calling the upstream diffusion object rather than
        reimplementing it (#2080).

        Args:
            x_0: The clean target the upstream expects, ``[B, 2, H, W]`` real /
                imaginary unless the adapter documents otherwise.
            batch: The rest of the batch, for upstreams that need more than
                ``x_0`` (Shen needs the acquisition mask's patch geometry).

        Returns:
            A scalar loss, on the upstream's own scale and with no weight from
            this repository applied.
        """

    @abstractmethod
    def forward(self, x: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor in canonical layout ``[B, C, H, W]``,
                complex dtype if k-space.

        Returns:
            Output tensor in canonical layout.
        """
        raise NotImplementedError

    def validation_sample(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch: dict[str, torch.Tensor] | None = None,
        *,
        mask: torch.Tensor,
        acceleration: float,
        slice_keys: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Run the AUTHORS' own multi-step reverse process on one cohort rung, for validation.

        ``forward`` is one denoise step; grading it at whatever timestep an absent
        argument defaults to is not the paper's reconstruction procedure. This is the
        validation-side sibling of :meth:`training_loss`: an adapter that can run its
        reverse process overrides this to return an actual reconstruction, and
        ``spectramr_baselines.strategy.UpstreamProcessStrategy``
        is the only caller (non-negotiable 6 -- resolved through the adapter, not a
        branch on baseline name).

        The measurement is ``fft2c(input_batch) * mask`` and nothing else. The mask is the
        cohort's rung mask, or, under ``VALIDATION_MASK_SOURCE = own_ladder``, the one this
        adapter's :meth:`validation_mask` returned for the level; the strategy owns the
        choice, so an adapter may not substitute a mask inside this call.

        Args:
            input_batch: The loader's fully sampled single repetition, ``[B, 2, H, W]``
                image domain; only its masked k-space may reach the reverse process.
            target_batch: The clean target. Scored by the caller, never sampled from.
            batch: The rest of the batch.
            mask: The validation mask, 1 = acquired, broadcastable to the image's
                ``fft2c`` k-space (``[B, 1, H, W]``), on the input's device.
            acceleration: The cohort level ``R`` the mask was built for, as labelled in
                the cascade rows.
            slice_keys: A stable identity per row (file and slice), from the strategy. An
                adapter that draws randomness seeds it on these, never on the row's
                position, so a score does not move with the batch size.

        Returns:
            A reconstruction in this adapter's native real layout, same shape as
            ``target_batch``.

        Raises:
            NotImplementedError: the base implementation always raises. An adapter
                that cannot run its reverse process (no wiring, or plumbing this
                adapter cannot supply on its own) must say so here rather than let a
                caller fall back to a single ``forward()`` and report the result as
                this baseline's reconstruction metric (non-negotiable 3).
        """
        del input_batch, target_batch, batch, mask, acceleration, slice_keys
        raise NotImplementedError(
            f"{type(self).__name__} has no wired reverse-sampling validation path. "
            "A single forward() at whatever timestep is left to default must not be "
            "reported as this baseline's reconstruction metric."
        )

    def validation_mask(
        self, level: float, shape: tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        """The ``[1, 1, H, W]`` mask this adapter's own ladder uses at cohort level ``level``.

        Read only for ``VALIDATION_MASK_SOURCE = own_ladder``; the base refuses.
        """
        del level, shape, device
        raise NotImplementedError(
            f"{type(self).__name__} declares no own validation mask ladder; it is scored on "
            "the cohort ladder the strategy passes in."
        )

    def training_accelerations(self) -> tuple[float, ...]:
        """Cohort levels whose rung masks this adapter trains on, drawn per sample.

        Empty (the default) when the upstream degrades the clean target itself; then
        ``training_loss`` receives no mask.
        """
        return ()

    def _record_unconsumed(self, kwargs: dict[str, object]) -> None:
        """Remember the ``**kwargs`` this adapter did not consume.

        Every adapter ends its signature with ``**kwargs``, so a YAML
        ``model_kwargs`` key that names nothing is accepted and dropped without
        a word. That is how ``baseline_fdb`` came to declare eleven knobs of
        which one was read, and how ``timesteps`` sat next to a parameter
        actually spelled ``bridge_steps`` — matching only because the default
        happened to agree.

        Rejecting them outright is the stricter fix and is NOT what this does:
        the factory injects framework-side kwargs (``kspace_log_scaled`` and
        friends) that no adapter signature names, so a bare ``if kwargs: raise``
        would refuse every arm. Recording them instead makes the drop **visible
        in the run summary** without changing what constructs, which is the half
        that can be fixed without a live training path to test against.
        """
        self._unconsumed_kwargs = sorted(str(k) for k in kwargs)

    def provenance(self) -> dict[str, str]:
        """Return adapter provenance metadata for the run summary.

        Override to add upstream-commit SHA or other adapter-specific
        keys. The base implementation returns the declared class-level
        attributes, plus whatever :meth:`_record_unconsumed` was handed.
        """
        return {
            "repo_name": self.REPO_NAME,
            "paper_ref": self.PAPER_REF,
            "preferred_mask_type": self.PREFERRED_MASK_TYPE,
            "preferred_fft_norm": self.PREFERRED_FFT_NORM.value,
            "coil_handling": self.COIL_HANDLING.value,
            # Empty string, not an absent key: "this adapter consumed everything
            # it was given" and "nobody asked the question" must not render alike.
            "unconsumed_model_kwargs": ", ".join(getattr(self, "_unconsumed_kwargs", [])),
        }
