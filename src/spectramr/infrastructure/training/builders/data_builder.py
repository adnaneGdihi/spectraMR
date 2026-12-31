"""Data Builder

Creates training, validation, test, and ablation data loaders via
``DataPipelineDirector``, which orchestrates the leaf builders
(build_transform_chain → the plane loaders).

Supports all pipeline modes (training, validation, ablation, HPO)
with consistent data loading from DataConfigSchema.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from spectramr.config.schemas.enums import SplitRole
from spectramr.config.schemas.validation import validation_declared_off
from spectramr.core.run_artifacts import scores_test_pass_only
from spectramr.infrastructure.builders.context import (
    BuilderContext,
    accepts_builder_context,
)

from .base import Builder

if TYPE_CHECKING:
    from spectramr.data.splits.split_provenance import SplitProvenance

logger = logging.getLogger(__name__)


def _unread_loaders_in_place(config: Any) -> Any:
    """``config`` with staging off when the run scores only the test set, else ``config``.

    Such a run reads at most one validation batch (the held-out twin's) from its train and
    validation loaders, so copying their files buys nothing. The test loader stages its own.
    """
    if not scores_test_pass_only(config):
        return config
    staging = config.data.staging.model_copy(update={"mode": "off"})
    return config.model_copy(update={"data": config.data.model_copy(update={"staging": staging})})


class DataBuilder(Builder):
    """Builds data loaders from configuration.

    Delegates to ``DataPipelineDirector`` which orchestrates the leaf builders.
    Returns a dictionary with keys like "train", "val", "test", and
    "ablation_*" when available.

    Supports:
    - Training/Validation: `build_train_val_loaders()`
    - Testing: `build_test_loader()`
    - Ablation: `build_ablation_subsets(subset_sizes)`
    """

    @accepts_builder_context
    def __init__(self, ctx: BuilderContext) -> None:
        config = ctx.config
        self._config = config
        self._device = ctx.device
        self._loaders: dict[str, Any] = {}
        #: The ``SplitProvenance`` of the train/val build's director, or ``None`` before it.
        self.split_provenance: SplitProvenance | None = None
        #: The run-level ``GroupVocabulary`` under ``data.groups``, else ``None``.
        self.group_vocabulary: Any = None
        #: The per-role worker decisions of the train/val build, copied from its director.
        self.worker_decisions: dict[str, Any] = {}
        self.sampler_overrides: dict[str, Any] = {}
        #: The report-mode batch-layout check of the train/val build, or ``None`` (multi-domain).
        self.batch_layout_check: Any = None
        #: Resolves ``data.sampling.patch_size: auto`` (see ``with_patch_resolver``).
        self._patch_resolver: Any = None
        #: The run's patch plan, copied from the director of the train/val build.
        self.patch_plan: Any = None

    def with_patch_resolver(self, resolver: Any) -> DataBuilder:
        """Resolve ``patch_size: auto`` with ``resolver`` (it holds the model and device)."""
        self._patch_resolver = resolver
        return self

    def build_train_val_loaders(self) -> DataBuilder:
        """Create train and validation data loaders.

        Returns:
            self: Enables fluent chaining
        """
        data_config = self._config.data if hasattr(self._config, "data") else None

        if data_config is None:
            raise ValueError("TrainingSettings.data is required to build loaders")

        try:
            # One field now, so one read. This used to be two: the short
            # ``val_batch_size`` via ``effective_val_batch_size``, then the long
            # ``validation_batch_size`` as a fallback -- which the property had
            # already consulted, so the fallback could never fire.
            val_cfg = getattr(self._config, "validation", None)
            _val_bs = val_cfg.loader.batch_size if val_cfg is not None else None
            # ``validation.enabled: false`` is honoured here, the one place a val loader is
            # attached: without one the loop has no validation event to run and no
            # reachability gate to fail (#673). The val dataset is still instantiated with
            # the train one; only the loader is withheld.
            validation_off = validation_declared_off(val_cfg)

            from spectramr.infrastructure.builders.directors.data_pipeline_director import (
                DataPipelineDirector,
            )

            director = DataPipelineDirector(
                BuilderContext(config=_unread_loaders_in_place(self._config), device=self._device)
            )
            director.patch_resolver = self._patch_resolver

            num_workers = data_config.loader.num_workers
            real_val = None  # data.mixed.validate_real
            val_shuffle = val_cfg.loader.shuffle if val_cfg else False

            # Multi-domain (domain adaptation) routes to the balancer instead
            # of the single-corpus loader. `data.multi_domain` is the declared
            # switch (schemas/data.py names this method in its description);
            # until now nothing called it, so `enabled: true` built an ordinary
            # single-domain loader and the run reported success (pitfall #16).
            # The balancer is loader-shaped (`__iter__`/`__len__`) and emits the
            # domain-tagged batches `strategies/domain_adaptation.py` unpacks.
            multi_domain = getattr(data_config, "multi_domain", None)
            if multi_domain is not None and multi_domain.enabled:
                logger.info(
                    "Multi-domain enabled: building %d domain loaders (balancing=%s)",
                    len(multi_domain.domains),
                    multi_domain.balancing,
                )
                train_loader = director.build_multi_domain_dataloaders(
                    num_workers=num_workers,
                )
                # Validation stays single-corpus: the balancer has no val half,
                # and a domain-tagged val set would make metrics incomparable
                # across arms. Built from the parent config unchanged -- except for
                # a balancer that scores each site on its own split (FedBN).
                if getattr(train_loader, "per_domain_validation", False):
                    val_loader = director.build_multi_domain_val_loader(
                        num_workers=num_workers,
                        val_batch_size=_val_bs,
                    )
                else:
                    _, val_loader = director.build_dataloaders(
                        num_workers=num_workers,
                        val_shuffle=val_shuffle,
                        val_batch_size=_val_bs,
                        split_role=SplitRole.TRAINING,
                        val_only=True,
                    )
            elif getattr(data_config, "mixed", None) is not None or isinstance(
                getattr(getattr(data_config, "scanner_twin", None), "item_mix", None), dict
            ):
                train_loader, val_loader = director.build_mixed_dataloaders(
                    num_workers=num_workers,
                    val_shuffle=val_shuffle,
                    val_batch_size=_val_bs,
                )
                real_val = director.real_val_loader
            else:
                train_loader, val_loader = director.build_dataloaders(
                    num_workers=num_workers,
                    val_shuffle=val_shuffle,
                    val_batch_size=_val_bs,
                    split_role=SplitRole.TRAINING,
                    # 1: every record is validation. The director refuses it for a trained model.
                    val_only=data_config.split.scores_every_record,
                )

            self.split_provenance = director.split_provenance
            self.group_vocabulary = director.group_vocabulary
            self.worker_decisions = dict(director.worker_decisions)
            self.patch_plan = director.patch_plan
            self.batch_layout_check = director.batch_layout_check
            if self.batch_layout_check is not None:
                self.batch_layout_check.bind_loaders(
                    {"train": train_loader, "val": val_loader},
                    director.patch_plan.loader_patch[-1] if director.patch_plan else None,
                )
            self.sampler_overrides = dict(director.sampler_overrides)
            if train_loader is not None:
                self._loaders["train"] = train_loader
            if val_loader is not None and validation_off:
                logger.info(
                    "validation.enabled=false: the val loader is not attached, so no "
                    "validation event will run and no best checkpoint will be written"
                )
                val_loader = None
            if val_loader is not None:
                self._loaders["val"] = val_loader
            if real_val is not None:
                if validation_off:
                    raise ValueError("data.mixed.validate_real needs validation.enabled")
                self._loaders["val_real"] = real_val
            logger.info(
                "Data loaders created: train=%s, val=%s",
                train_loader is not None,
                val_loader is not None,
            )
        except Exception as exc:
            raise ValueError(f"Failed to create data loaders: {exc}") from exc

        return self

    def build_test_loader(self) -> DataBuilder:
        """Create the held-out test loader when ``data.source.test_index_path`` is declared.

        Returns:
            self: Enables fluent chaining
        """
        from spectramr.infrastructure.builders.directors.test_split import (
            build_test_loader,
            declares_test_set,
        )

        if not declares_test_set(self._config):
            return self
        self._loaders["test"] = build_test_loader(
            self._config,
            self._device,
            num_workers=int(self._config.data.loader.num_workers),
            persistent_workers=False,
        )
        return self

    def build_ablation_subsets(
        self,
        subset_fractions: list[float],
        seed: int | None = None,
    ) -> DataBuilder:
        """Refused: the plane has no data-fraction subset loader, and a ``Subset`` of a plane
        dataset would be served by a torch process-worker loader.

        Raises:
            PlaneRefused: always.
        """
        from spectramr.data.plane_spec.errors import PlaneRefused

        raise PlaneRefused(
            "loader", "ablation_subsets", None,
            "a Subset of a plane dataset would be served by a torch process-worker loader",
        )  # fmt: skip

    def validate(self) -> DataBuilder:
        """Validate that at least one loader exists."""
        if not self._loaders:
            raise ValueError(
                "No dataloaders created. Call build_train_val_loaders() or "
                "build_test_loader() first."
            )
        return self

    def build(self) -> dict[str, Any]:
        if not self._loaders:
            raise ValueError("No dataloaders created. Call a build_* method first.")
        return dict(self._loaders)
