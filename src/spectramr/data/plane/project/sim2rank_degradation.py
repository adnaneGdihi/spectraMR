"""``Sim2RankDegradationTransform`` as a Rust stage (``transforms::project::sim2rank``). The ``(source, axis)`` kernel is ``degrade/``; the
stage only lays out the volume and draws ``(theta, master seed)`` per sample. Draws equal the
owner's in distribution only, except where a parity ``given`` injects them. Each call's history
entry carries the applied ``theta_applied`` and ``master_seed_applied``. Refused by name:
``input_keys``, any op ``degrade/`` does not port, and a phase-only or coil-requiring registry
axis on a real input."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from spectramr.data.chain.registry import register_transform
from spectramr.data.plane._native import native
from spectramr.data.plane.subject import Subject
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.plane_spec.pe_layout import pe_axis_of_plane_dim
from spectramr.data.plane_spec.stage_constants import DEFAULT_SOURCE
from spectramr.data.stage_common import stage_records
from spectramr.data.stage_common.stage_options import sim2rank_theta_range
from spectramr.infrastructure.physics.degradations.registry import DEGRADATION_REGISTRY
from spectramr.infrastructure.physics.degradations.registry_queries import is_phase_only
from spectramr.infrastructure.physics.degradations.spec import Requirement


@register_transform(
    "sim2rank_degradation",
    randomness="per_sample_seeded",
    placement="augmentation",
    modifies=("input",),
)
class Sim2RankDegradationTransform(Transform):
    # The stage writes the history entry itself, with the draws it applied.
    _plane_records_history = False

    #: Constructor kwargs owned by the chain config, as the owner's.
    CHAIN_CONFIG_KWARGS: ClassVar[dict[str, tuple[str, str]]] = {
        "phase_encode_axis": ("phase_encode_axis", "data.acquisition.phase_encode_axis"),
        "input_domain": ("output_domain", "data.domain.output"),
    }

    def __init__(
        self,
        *,
        axis: str,
        theta: float | Sequence[float],
        phase_encode_axis: int,
        input_domain: str = "image",
        source: str = DEFAULT_SOURCE,
        axis_kwargs: Mapping[str, Any] | None = None,
        input_keys: Mapping[str, Any] | None = None,
        run_seed: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        # On the instance, so a compiled chain calls ``apply_transform`` instead of the stage.
        self._plane_stage = "Sim2RankDegradationTransform"
        if input_domain != "image":
            raise ValueError(
                f"Sim2RankDegradationTransform: data.domain.output={input_domain!r}; "
                "the operations act on image slices."
            )
        self.axis = axis
        self.theta = sim2rank_theta_range(theta)
        self.phase_encode_axis = int(phase_encode_axis)
        self.pe_axis, _ = pe_axis_of_plane_dim(self.phase_encode_axis)
        self.source = source
        self.axis_kwargs = dict(axis_kwargs or {})
        self.input_keys = dict(input_keys or {})
        self.run_seed = run_seed
        # Per-sample draws live in each sample's history entry, so the shell's stays unset.
        self.last_draw = None
        spec = DEGRADATION_REGISTRY.get(axis) if source == "physics_registry" else None
        self._phase_only = spec is not None and is_phase_only(axis)
        self._multicoil = spec is not None and Requirement.MULTICOIL in spec.requires

    _plane_options = NativeStage._plane_options

    def _check_complex(self, subject: Subject) -> None:
        """Refuse a real input for an axis that acts only on complex (or coil) data."""
        if not (self._phase_only or self._multicoil) or "input" not in subject:
            return
        data = subject["input"].data
        if data.is_complex():
            return
        if self._phase_only:
            raise ValueError(
                f"sim2rank_degradation: axis {self.axis!r} moves only phase, and input is a "
                "real magnitude image; the result would equal the input. Serve complex input."
            )
        raise ValueError(
            f"sim2rank_degradation: axis {self.axis!r} needs coil-resolved complex input; got "
            f"real {tuple(data.shape)} whose channels are not known to be coils."
        )

    def apply_transform(self, subject: Subject) -> Subject:
        self._check_complex(subject)
        return native.plane_stage_apply(self, subject)

    _plane_native_apply = apply_transform
    applied_record = stage_records.sim2rank_record
