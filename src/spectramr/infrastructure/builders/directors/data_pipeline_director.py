"""Data Pipeline Director: orchestrates the data loading components using fluent builders."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal, overload

from torch.utils.data import DataLoader

from spectramr.config.schemas.enums import SplitRole
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.builders.context import (
    BuilderContext,
    accepts_builder_context,
)
from spectramr.infrastructure.builders.directors.build_guard import guard_and_stamp
from spectramr.infrastructure.builders.directors.build_loader_request import (
    shape_validation,
    train_route_and_request,
)
from spectramr.infrastructure.builders.directors.build_preflight import (
    mount_loader_chain,
    preflight_plane,
)
from spectramr.infrastructure.builders.directors.build_prepare import prepare_build
from spectramr.infrastructure.builders.directors.build_support import (  # noqa: F401
    _Build,
    _self_indexed_dataset_types,
    _slice_records_fill_patch,
)
from spectramr.infrastructure.builders.directors.domain_overrides import (  # noqa: F401
    _DOMAIN_OVERRIDE_DESTINATIONS,
    _apply_domain_overrides,
)
from spectramr.infrastructure.builders.directors.mixed import build_mixed_dataloaders
from spectramr.infrastructure.builders.directors.multi_domain import (
    build_multi_domain_dataloaders,
    build_multi_domain_val_loader,
)
from spectramr.infrastructure.builders.directors.optional_wrappers import (
    wrap_lazy_encode,
)
from spectramr.infrastructure.builders.directors.validation_subset import (
    strided_validation_subset,  # noqa: F401
)
from spectramr.infrastructure.builders.directors.volume_sampling import (
    _build_slice_sampler,  # noqa: F401
)
from spectramr.infrastructure.builders.directors.wrapper_flags import (  # noqa: F401
    optional_wrappers_declared,
    resolve_sfc_expose_flags,
)

if TYPE_CHECKING:
    from spectramr.config.settings import TrainingSettings  # noqa: F401  (docstring ref)

logger = logging.getLogger(__name__)


class DataPipelineDirector:
    """Orchestrates data builders (DatasetInstantiator, TransformBuilder)
    to create training and validation data loaders.
    """

    @accepts_builder_context
    def __init__(self, ctx: BuilderContext) -> None:
        config = ctx.config
        self._config = config
        #: The run's resolved device, ``None`` from a caller that has none: a loader's transform
        #: chain runs there (``data/plane/device_chain.py``).
        self.device: Any = ctx.device
        #: Where each built role's chain runs (``ChainPlacement``), decided by ``preflight_plane``.
        self.chain_placement: dict = {}
        from spectramr.data.splits.split_provenance import SplitProvenance

        #: The split stamps of this director's builds (``provenance.json`` ``data_split``).
        self.split_provenance: SplitProvenance = SplitProvenance()
        #: The worker count, persistence and reason each loader was built with, per role
        #: (``train``/``val``). Written by ``build_dataloaders``; the one owner of this fact.
        self.worker_decisions: dict = {}
        #: Resolves ``data.sampling.patch_size: auto``; set by the caller that holds the model.
        self.patch_resolver: Any = None
        #: The run's patch plan, built once by ``build_dataloaders`` (see ``patch_plan``).
        self.patch_plan: Any = None
        #: The ``walk_chain`` steps the train and val chains were composed from, by owner role;
        #: the plane spec reads these rather than building the chain a second time.
        self.chain_steps: dict = {}
        #: The validated ``PlaneSpec`` of the last ``build_dataloaders`` build.
        self.plane_spec: Any = None
        #: Report-mode batch-layout check of the last train/val build (``data/layout_check.py``).
        self.batch_layout_check: Any = None
        #: Explicit ``data.sampling`` values the train sampler block replaced (K6).
        self.sampler_overrides: dict[str, Any] = {}
        #: The train/val records the last build guarded; the union of domain trains, once built.
        self.served_records: dict = {}
        self.real_val_loader: Any = None  # data.mixed.validate_real
        self._domain_train: list | None = None
        #: The run-level ``GroupVocabulary`` under ``data.groups``, else ``None``.
        self.group_vocabulary: Any = None
        self.group_sampler: Any = None
        #: The records ``data.split.test_sites`` dropped in the last build (kept out of provenance).
        self.site_test_records: list = []

    @overload
    def build_dataloaders(
        self,
        num_workers: int | None = None,
        pin_memory: bool | None = None,
        val_shuffle: bool = False,
        val_batch_size: int | None = None,
        persistent_workers: bool | None = None,
        split_role: SplitRole = SplitRole.TRAINING,
        val_only: Literal[False] = False,
        train_only: Literal[False] = False,
    ) -> tuple[DataLoader, DataLoader]: ...

    @overload
    def build_dataloaders(
        self,
        num_workers: int | None = None,
        pin_memory: bool | None = None,
        val_shuffle: bool = False,
        val_batch_size: int | None = None,
        persistent_workers: bool | None = None,
        split_role: SplitRole = SplitRole.TRAINING,
        *,
        val_only: Literal[True],
    ) -> tuple[None, DataLoader]: ...

    @overload
    def build_dataloaders(
        self,
        num_workers: int | None = None,
        pin_memory: bool | None = None,
        val_shuffle: bool = False,
        val_batch_size: int | None = None,
        persistent_workers: bool | None = None,
        split_role: SplitRole = SplitRole.TRAINING,
        val_only: Literal[False] = False,
        *,
        train_only: Literal[True],
    ) -> tuple[DataLoader, None]: ...

    def build_dataloaders(
        self,
        num_workers: int | None = None,
        pin_memory: bool | None = None,
        val_shuffle: bool = False,
        val_batch_size: int | None = None,
        persistent_workers: bool | None = None,
        split_role: SplitRole = SplitRole.TRAINING,
        val_only: bool = False,
        train_only: bool = False,
    ) -> tuple[Any, Any]:
        """Create training and validation data loaders, served by the Rust data plane.

        ``val_only=True`` returns ``(None, val_loader)``, ``train_only=True`` ``(train_loader,
        None)``; ``persistent_workers=None`` reads ``data.loader.persistent_workers`` and
        ``split_role`` picks the split guard (``EVALUATION`` hashes the served side only). The
        ``PlaneSpec`` is validated before any dataset exists; what the plane cannot serve raises
        ``PlaneRefused``. The only loader entry production reaches
        (``tests/architecture/test_plane_entry_callers.py``).
        """
        from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
        from spectramr.data.chain.chain_plan import chain_from_steps
        from spectramr.data.plane import director_build as plane_build

        config = self._config
        build = self.preflight_plane(
            num_workers, pin_memory, persistent_workers, split_role, train_only, val_only
        )
        build.stamps["plane"] = plane_build.plane_stamp(self.plane_spec, self.patch_plan, build)
        logger.info("data plane build: spec digest %s", build.stamps["plane"]["plane_spec_digest"])
        chains = {role: chain_from_steps(self.chain_steps[role]) for role in ("train", "val")}
        train_ds, val_ds = DatasetInstantiator.create_datasets(
            build.data_config,
            build.train_index,
            build.val_index,
            chains["train"],
            chains["val"],
            coil_plan=build.torchio_config.coil_plan,
            seed_plan=SeedPlan.for_data(config),
            sides=build.sides,
        )
        for dataset in (train_ds, val_ds):
            # A dataset that computes its items does so on the run's device, or refuses it.
            if (bind := getattr(dataset, "bind_device", None)) is not None:
                bind(self.device)
        train_ds, val_ds = self._guard_and_stamp(build, train_ds, val_ds, split_role, plane=True)
        train_ds, val_ds = wrap_lazy_encode(train_ds, val_ds, build.data_config, plan=build.plan)
        sfc_flags = resolve_sfc_expose_flags(build.data_config)
        train_ds, val_ds = plane_build.wrap_served(train_ds, val_ds, sfc_flags, config.physics)
        reads = {} if val_ds is None else {"val": (val_ds, val_shuffle)}
        val_ds, batch_size = self._shape_validation(build, val_ds, val_batch_size)

        def _val():
            loader = plane_build.build_plane_val_loader(
                build.data_config, val_ds, plan=build.plan, batch_size=batch_size,
                shuffle=val_shuffle, loader_patch=self.patch_plan.loader_patch,
            )  # fmt: skip
            return self._mount_chain(loader, chains["val"], "val", "full_slice")

        stamp_reads = plane_build.stamp_read_plan
        if val_only:
            self.split_provenance = stamp_reads(self.split_provenance, build.data_config, reads)
            return None, _val()
        route, request = self._train_route_and_request(build, train_ds)
        reads["train"] = (train_ds, plane_build.train_shuffled(route, request))
        self.split_provenance = stamp_reads(self.split_provenance, build.data_config, reads)
        train = plane_build.build_plane_train_loader(route, request, plan=build.plan)
        self.split_provenance = plane_build.stamp_train_loader(self.split_provenance, train)
        self._mount_chain(train, chains["train"], "train", route)
        return train, (None if train_only else _val())

    # The build phases live in their own modules; assigned here they bind as methods.
    _prepare_build = prepare_build
    preflight_plane = preflight_plane
    _mount_chain = mount_loader_chain
    _guard_and_stamp = guard_and_stamp
    _shape_validation = shape_validation
    _train_route_and_request = train_route_and_request
    build_mixed_dataloaders = build_mixed_dataloaders
    build_multi_domain_dataloaders = build_multi_domain_dataloaders
    build_multi_domain_val_loader = build_multi_domain_val_loader
