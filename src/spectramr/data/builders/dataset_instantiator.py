"""Dataset Instantiator Builder.

Responsible for selecting the correct Dataset class ( Universal, M4RawRepetition,
ContrastAwarePair, etc.) and instantiating it with the resolved indices and transforms.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from torch.utils.data import Dataset

from spectramr.config.data_config import DataConfig
from spectramr.core.seeding import SeedPlan, plan_data_sample_root
from spectramr.data.index.manifest_loader import ManifestLoader
from spectramr.data.index.paired_partition import reads_paired_manifest, refuse_ignored_targets
from spectramr.data.index.recorded_subjects import (
    RecordedSubjectsDataset,
    subject_file_records,
)
from spectramr.data.layout import layout_for
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.plane_spec.coil_plan import CoilPlan, plan_without_chain
from spectramr.data.plane_spec.errors import NOT_PORTED, PlaneRefused, unserved_dataset
from spectramr.data.plane_spec.m4raw_dataset_options import m4raw_split
from spectramr.data.plane_spec.patch_plan import declared_patch_size
from spectramr.data.splits.group_tagging import (
    m4raw_sample_paths,
    tag_splits_with_groups,
    universal_sample_paths,
)
from spectramr.data.staging.dirs import stage_paths, stage_roots, stage_stems
from spectramr.data.staging.routes import route_for, stage_records, staging_refusal

if TYPE_CHECKING:  # annotation-only: the plane needs the native extension at import
    from spectramr.data.plane import Compose

logger = logging.getLogger(__name__)


from spectramr.data.builders.dataset_routes import (  # noqa: E402
    BuildSides,
    get_dataset_creator,
    register_dataset,
)
from spectramr.data.builders.noncartesian_route import noncartesian_datasets  # noqa: E402
from spectramr.data.builders.scanner_twin_route import scanner_twin_datasets  # noqa: E402
from spectramr.data.builders.solver_items_route import solver_items_datasets  # noqa: E402


def _unbuilt(*_args: Any, **_kwargs: Any) -> None:
    return None


def _built_or_none(dataset_cls: Any, built: bool) -> Any:
    """``dataset_cls``, or a stand-in returning None for a split the build does not need."""
    return dataset_cls if built else _unbuilt


def _built_or_refused(dataset_cls: Any, built: bool) -> Any:
    """``dataset_cls``, or its ``refuse_unbuilt``: the split's refusals run, nothing is built."""
    return dataset_cls if built else dataset_cls.refuse_unbuilt


def _len_or_unbuilt(ds: Any) -> int | str:
    return "unbuilt" if ds is None else len(ds)


def _register_route(
    name, fn, indexed: bool, serves: str, plain_loader: bool = False, *, one_sided: bool = False
) -> None:
    """Register one row of the built-in route table; a 5th element is the ``plain_loader`` flag."""
    register_dataset(
        name, fn, indexed=indexed, serves=serves, plain_loader=plain_loader, one_sided=one_sided
    )


def _refuse_mrixfields(*_args: Any, **_kwargs: Any) -> tuple[Any, Any]:
    """The ``mrixfields`` route's creator: the name stays registered so it is refused, not rerouted."""
    raise unserved_dataset("mrixfields", "mrixfields")


class DatasetInstantiator:
    """Builder class for instantiating specialized MRI datasets."""

    #: Registration is lazy-but-once: the creators are ``classmethod``/
    #: ``staticmethod`` attributes, so they cannot be decorated at definition
    #: time without binding gymnastics. Calling this from ``create_datasets``
    #: keeps the registry populated no matter which entry point runs first,
    #: and the idempotence check in ``register_dataset`` makes repeat calls
    #: free.
    _REGISTERED = False

    @classmethod
    def _ensure_registered(cls) -> None:
        if cls._REGISTERED:
            return
        # (name, creator, indexed, serves[, plain_loader])
        routes = [
            (
                "m4raw",
                cls._create_m4raw_repetition,
                True,
                "M4Raw multi-coil multi-repetition k-space (HDF5)",
            ),
            (
                "contrast_aware_paired",
                cls._create_contrast_aware,
                True,
                "paired NIfTI with per-contrast normalisation",
            ),
            ("nifti", cls._create_nifti_universal, True, "NIfTI volumes"),
            (
                "nifti_paired",
                cls._create_nifti_universal,
                True,
                "paired NIfTI for translation",
            ),
            ("dicom", cls._create_nifti_universal, True, "DICOM series"),
            (
                "mrixfields",
                _refuse_mrixfields,
                True,
                "MRIxFields2026 multi-field paired translation",
                True,
            ),
            (
                "preprocessed",
                cls._create_preprocessed_dataset,
                False,
                "preprocessed pipeline outputs",
            ),
            (
                "synthetic",
                cls._create_synthetic_dataset,
                False,
                "synthetic smoke-test data",
            ),
            (
                "pde_synthetic",
                cls._create_pde_synthetic_dataset,
                False,
                "PDE benchmarks (Burgers, Darcy)",
            ),
            (
                "quantitative",
                cls._create_quantitative_dataset,
                False,
                "quantitative parameter maps (T1/T2/PD)",
            ),
            (
                "m4raw_triplet",
                cls._create_m4raw_triplet,
                False,
                "co-registered M4Raw T1/T2/FLAIR triplets in noise units",
            ),
            ("cine", cls._create_cine_dataset, False, "4-D cine MRI"),
            (
                "bart_kspace",
                cls._create_bart_dataset,
                False,
                "BART .cfl/.hdr non-Cartesian / multi-coil k-space",
            ),
            (
                "bids_paired",
                cls._create_bids_paired_dataset,
                False,
                "BIDS low-field/high-field paired NIfTI",
            ),
            (
                "png_paired",
                cls._create_png_paired_dataset,
                False,
                "paired-PNG super-resolution",
            ),
            (
                "field_ref",
                cls._create_field_ref_dataset,
                False,
                "NIfTI real-B0/B1 field reference",
            ),
            (
                "ismrmrd_kspace",
                cls._create_ismrmrd_dataset,
                False,
                "ISMRMRD measured-trajectory k-space",
            ),
            (
                "oracle_bssfp",
                cls._create_oracle_bssfp_dataset,
                False,
                "phase-cycled bSSFP + analytical Hz B0",
            ),
            (
                "npy_slice",
                cls._create_npy_slice_dataset,
                False,
                "pre-paired .npy slices",
                True,
            ),
            (
                "fmri",
                cls._create_fmri_dataset,
                False,
                "4-D BOLD series with a legible time axis",
            ),
            (
                "flow_synthetic",
                cls._create_flow_synthetic,
                False,
                "analytic 4D-flow phantom (phase-contrast cine, k-space slices)",
                True,
            ),
            (
                "noncartesian_samples",
                noncartesian_datasets,
                False,
                "multicoil k-space off the grid with trajectory, density, coil maps and reference",
                True,
            ),
            (
                "solver_items",
                solver_items_datasets,
                False,
                "the named arrays, units and references of a spectramr_io solver's items",
                True,
            ),
            (
                "scanner_twin",
                cls._create_scanner_twin,
                False,
                "SIMULATED patients scanned by a Pulseq spin echo, under a condition schedule",
                True,
            ),
        ]
        # Creators that take ``sides=`` and build only the requested split.
        one_sided = {"m4raw", "nifti", "nifti_paired", "dicom", "mrixfields", "contrast_aware_paired"}
        for row in routes:
            _register_route(*row, one_sided=row[0] in one_sided)

        # Out-of-tree datasets: the ONLY seam by which a ``register_dataset``
        # call made OUTSIDE the spectramr tree joins DATASET_REGISTRY. Mirrors
        # ``populate_model_registry``'s ``discover_plugins("spectramr.models")``.
        #
        # Adding "spectramr.datasets" to ``ENTRY_POINT_GROUPS`` alone would have
        # been the registered-but-unwired shape non-negotiable 16 is about: the
        # group would exist, a plugin could declare it, and nothing would ever
        # read it. This call is what makes the group real.
        from spectramr.plugins import discover_plugins

        discover_plugins("spectramr.datasets")

        cls._REGISTERED = True

    #: ``(config, plan)`` handed to the last ``create_datasets`` call.
    _coil_plan: tuple[Any, CoilPlan | None] = (None, None)
    #: Routes whose creator resolves its dataset class through ``PLANE``; any other is refused.
    _CLASS_SEAMED_ROUTES = frozenset(
        {
            "kspace",
            "m4raw",
            "nifti",
            "nifti_paired",
            "contrast_aware_paired",
            "quantitative",
            "synthetic",
            "pde_synthetic",
            "flow_synthetic",
            "noncartesian_samples",
            "solver_items",
            "scanner_twin",
            "oracle_bssfp",
            "npy_slice",
            "m4raw_triplet",
            "bart_kspace",
            "ismrmrd_kspace",
            "cine",
            "bids_paired",
            "png_paired",
            "field_ref",
            "fmri",
            "preprocessed",
            "dicom",
        }
    )

    @classmethod
    def _coil_plan_for(cls, config: Any) -> CoilPlan:
        """The chain's plan for ``config``, bound by the ``create_datasets`` call that builds it.
        Unbound (a route built outside ``create_datasets``) is chain-free: the declared mode."""
        bound, plan = cls._coil_plan
        if bound is not None and bound is not config:
            raise ValueError("the coil plan bound by create_datasets is for another config")
        return plan if plan is not None else plan_without_chain(config)

    @classmethod
    def create_datasets(
        cls,
        config: DataConfig,
        train_index: list[dict[str, Any]],
        val_index: list[dict[str, Any]],
        train_transforms: Compose | None,
        val_transforms: Compose | None,
        coil_plan: CoilPlan | None = None,
        seed_plan: SeedPlan | None = None,
        sides: BuildSides = BuildSides.BOTH,
    ) -> tuple[Dataset | None, Dataset | None]:
        """Both splits' datasets, built from the plane classes; a ``one_sided`` route builds only
        ``sides`` and returns None for the other, any other route builds both and the caller drops
        the unrequested one.

        Raises:
            PlaneRefused: this route is not seamed (``image_folder`` and ``mrixfields`` by name).
        """
        if coil_plan is None:
            chained = [
                name
                for name, tf in (("train", train_transforms), ("validation", val_transforms))
                if tf is not None
            ]
            if chained:
                raise ValueError(
                    f"create_datasets got the {' and '.join(chained)} split's transform chain "
                    "without the chain's coil_plan; the coil plan is the chain's, so pass it"
                )
        # The split and fixed-by-design streams of the routes that draw them (npy_slice, flow_synthetic).
        cls._seed_plan = seed_plan
        # The chain's plan, bound to the config it was resolved for (see `_coil_plan_for`).
        cls._coil_plan = (config, coil_plan)
        try:
            return cls._dispatch_route(
                config, train_index, val_index, train_transforms, val_transforms, sides
            )
        finally:
            cls._coil_plan = (None, None)

    @classmethod
    def _dispatch_route(
        cls,
        config: DataConfig,
        train_index: list[dict[str, Any]],
        val_index: list[dict[str, Any]],
        train_transforms: Compose | None,
        val_transforms: Compose | None,
        sides: BuildSides,
    ) -> tuple[Dataset | None, Dataset | None]:
        route = route_for(config)
        if route in NOT_PORTED:
            raise unserved_dataset(route, route)
        if route not in cls._CLASS_SEAMED_ROUTES:
            seamed = sorted(cls._CLASS_SEAMED_ROUTES)
            raise PlaneRefused("dataset", route, None, f"PLANE builds only {seamed}")
        load_sensitivity = config.dataset_type != "image"

        num_virtual_coils = config.coils.num_virtual_coils

        # Only the contrast_aware_paired route stamps the per-record field pair.
        if config.expose.field_strength_pair and config.dataset_type != "contrast_aware_paired":
            raise ValueError(
                "data.expose.field_strength_pair is read only by dataset_type "
                f"'contrast_aware_paired', but this arm routes to {config.dataset_type!r}, "
                "which would ignore it. Use contrast_aware_paired or remove the knob."
            )

        cls._ensure_registered()
        # Before any loader exists: a route that would read the shared filesystem under
        # node_local is refused here, never built in place.
        refusal = staging_refusal(config)
        if refusal is not None:
            raise ValueError(refusal)

        # --- O(1) registry dispatch (CLAUDE.md non-negotiable #6) ------------
        # This replaced a 21-branch if/elif chain. Because the branch labels
        # were hand-written and the schema folds aliases BEFORE dispatch, ten
        # labels were unreachable and one canonical type (``graph_mri``) had no
        # branch at all. Membership in a registry is checkable; a chain is not.
        route = route_for(config)
        creator = get_dataset_creator(route)
        if creator is not None:
            cls._refuse_image_domain_crop(config, route=route)
            if creator.one_sided:
                return creator.fn(
                    config, train_index, val_index, train_transforms, val_transforms, sides=sides
                )
            if creator.indexed:
                return creator.fn(config, train_index, val_index, train_transforms, val_transforms)
            return creator.fn(config, train_transforms, val_transforms)

        # Residual routes resolved by ``route_for``: not keyed on dataset_type alone.
        if route == "image_folder":
            cls._refuse_image_domain_crop(config, route=route)
            return cls._create_image_folder_dataset(config, train_transforms, val_transforms)
        return cls._create_fastmri_universal(
            config,
            train_index,
            val_index,
            train_transforms,
            val_transforms,
            load_sensitivity,
            num_virtual_coils,
            sides=sides,
        )

    @staticmethod
    def _create_m4raw_repetition(
        config,
        train_index,
        val_index,
        train_tfm,
        val_tfm,
        num_virtual_coils=4,
        *,
        sides: BuildSides = BuildSides.BOTH,
    ):
        """Create M4Raw repetition dataset (cross-contrast or single-contrast).

        Args:
            config: DataConfigSchema instance.
            train_index: Training file index records.
            val_index: Validation file index records.
            train_tfm: Training transforms.
            val_tfm: Validation transforms.
            num_virtual_coils: Number of virtual coils for SVD.

        Returns:
            Tuple of (train_dataset, val_dataset).
        """
        from spectramr.data.index.path_resolver import PathResolver
        from spectramr.data.m4raw.coil_maps import map_key

        dataset_cls = PLANE.dataset("M4RawRepetitionDataset")
        single_contrast = config.pairing.single_contrast

        # Before any loader exists, so a worker only opens a finished node-local copy.
        train_index, val_index = stage_records(
            config.staging, "m4raw", train_index, val_index, built=sides.built
        )
        train_h5 = [Path(r["primary_path"]) for r in train_index]
        val_h5 = [Path(r["primary_path"]) for r in val_index]

        if not val_h5 and config.split.validation_fraction > 0:
            raise ValueError(
                "M4Raw validation split is empty while validation_split="
                f"{config.split.validation_fraction!r} > 0. Reusing the training files "
                "for validation would leak validation into training; provide a "
                "separate validation manifest (>= 2 files total), or set "
                "validation_split: 0 for an explicit train-only run."
            )

        # Resolved like every other data path, so a cluster-relative root works from any checkout.
        coil_maps_root = (
            None if config.coil_maps_root is None else PathResolver.resolve(config.coil_maps_root)
        )
        # An unbuilt split only checks that its maps exist, so it keeps the source root.
        staged_maps_root = coil_maps_root
        if coil_maps_root is not None:
            read = (train_h5 if sides.train else []) + (val_h5 if sides.val else [])
            names = {f"{map_key(p.stem)}.pt" for p in read}
            (staged_maps_root,) = stage_roots(
                config.staging, "m4raw", [coil_maps_root], names=names
            )
        nex_shift_root = (
            None if config.nex_shift_root is None else PathResolver.resolve(config.nex_shift_root)
        )
        if nex_shift_root is not None:
            (nex_shift_root,) = stage_roots(config.staging, "m4raw", [nex_shift_root])
        # Resolved and staged here (host paths); every other kwarg comes from m4raw_split.
        noise_covariance_root = (
            None
            if config.noise_covariance_root is None
            else PathResolver.resolve(config.noise_covariance_root)
        )
        if noise_covariance_root is not None:
            (noise_covariance_root,) = stage_roots(
                config.staging, "m4raw", [noise_covariance_root]
            )
        roots = {
            "nex_shift_root": nex_shift_root,
            "noise_covariance_root": noise_covariance_root,
        }
        pair_seed = plan_data_sample_root(DatasetInstantiator._require_seed_plan("m4raw_repetition"))
        maps_roots = [staged_maps_root if on else coil_maps_root for on in sides.built]
        split_kw = {
            validation: m4raw_split(
                config,
                validation=validation,
                run_seed=pair_seed,
                coil_plan=DatasetInstantiator._coil_plan_for(config),
                roots=roots | {"coil_maps_root": maps_root},
                num_virtual_coils=num_virtual_coils,
            )
            for validation, maps_root in zip((False, True), maps_roots, strict=True)
        }
        train_kw, val_kw = split_kw[False], split_kw[True]
        use_reps = train_kw["use_repetitions"]
        slice_level_records = config.slice_level_records
        if config.nex_registration != "none" and train_kw["nex_registration"] == "none":
            logger.info(
                "[M4Raw] nex_registration=%r applies to the validation split only: "
                "target_mode=%r takes its training target from one repetition.",
                config.nex_registration,
                config.target_mode,
            )

        train_ds = _built_or_refused(dataset_cls, sides.train)(
            train_h5, transform=train_tfm, **train_kw
        )
        val_ds = _built_or_refused(dataset_cls, sides.val)(val_h5, transform=val_tfm, **val_kw)
        mc = config.multi_contrast
        if mc.vendor_map:
            from spectramr.data.index.vendor_ids import vendor_ids_by_path

            vmap, nv = mc.vendor_map, mc.n_vendors
            tagged_cls = PLANE.dataset("VendorTaggedDataset")
            # Both splits' records are checked against the map; only a built split is wrapped.
            train_vendors = vendor_ids_by_path(train_index, train_h5, vmap, nv)
            val_vendors = vendor_ids_by_path(val_index, val_h5, vmap, nv)
            if train_ds is not None:
                train_ds = tagged_cls(train_ds, train_vendors)
            if val_ds is not None:
                val_ds = tagged_cls(val_ds, val_vendors)
        site_kw = {"site_file_name_pattern": config.split.site_file_name_pattern}
        train_ds, val_ds = tag_splits_with_groups(
            config.groups, train_ds, val_ds, train_index, val_index, m4raw_sample_paths, **site_kw
        )
        unit = "slice records" if slice_level_records else "groups"
        logger.info(
            f"[DATASET] M4RawRepetitionDataset with {_len_or_unbuilt(train_ds)} train {unit}, "
            f"{_len_or_unbuilt(val_ds)} val {unit} (single_contrast={single_contrast}, "
            f"use_repetitions={use_reps}, slice_level_records={slice_level_records})"
        )
        return train_ds, val_ds

    @staticmethod
    def _create_contrast_aware(
        config, train_index, val_index, train_tfm, val_tfm, *, sides=BuildSides.BOTH
    ):
        from spectramr.data.index.contrast_records import ContrastConfig

        train_index, val_index = stage_records(
            config.staging, "contrast_aware_paired", train_index, val_index,
            built=sides.built,
        )  # fmt: skip
        if not config.input_contrast or not config.target_contrast:
            raise ValueError(
                "contrast_aware_paired requires 'input_contrast' and 'target_contrast'"
            )

        # Pydantic v2: use .model_dump() (v1 .dict() raises AttributeError)
        in_c = ContrastConfig(**config.input_contrast.model_dump())
        tgt_c = ContrastConfig(**config.target_contrast.model_dump())

        bidirectional_mode = config.pairing.bidirectional_mode
        allow_unpaired = config.pairing.allow_unpaired
        hf_resolution = config.pairing.hf_resolution
        expose_pair = bool(config.expose.field_strength_pair)

        paired_cls = PLANE.dataset("ContrastAwarePairedDataset")
        if config.pairing.unpaired_training:
            # Independent A/B draws for the cyclegan/cut batch contract. Validation
            # subjects are excluded from both pools so the held-out cohort cannot leak.
            train_ds = _built_or_refused(PLANE.dataset("UnpairedDomainDataset"), sides.train)(
                index=train_index,
                input_contrast=in_c,
                target_contrast=tgt_c,
                transform=train_tfm,
                disjoint_subjects=config.pairing.disjoint_subjects,
                exclude_subjects={str(r.get("subject_id")) for r in val_index},
                expose_field_strength_pair=expose_pair,
            )
        else:
            train_ds = _built_or_refused(paired_cls, sides.train)(
                index=train_index,
                input_contrast=in_c,
                target_contrast=tgt_c,
                io_strategy="nifti",
                transform=train_tfm,
                verify_contrast=True,
                skip_nan_samples=True,
                max_skip_attempts=10,
                bidirectional_mode=bidirectional_mode,
                allow_unpaired=False,  # paired training: unpaired records never reach a loss
                expose_field_strength_pair=expose_pair,
            )
        val_ds = _built_or_refused(paired_cls, sides.val)(
            index=val_index,
            input_contrast=in_c,
            target_contrast=tgt_c,
            io_strategy="nifti",
            transform=val_tfm,
            verify_contrast=True,
            skip_nan_samples=True,
            max_skip_attempts=10,
            bidirectional_mode=bidirectional_mode,
            allow_unpaired=allow_unpaired,  # val may include unpaired ULF subjects
            expose_field_strength_pair=expose_pair,
        )
        logger.info(
            f"[DATASET] ContrastAwarePairedDataset: input={in_c.name}, target={tgt_c.name}, "
            f"bidirectional_mode={bidirectional_mode}, allow_unpaired={allow_unpaired}, "
            f"hf_resolution={hf_resolution!r}"
        )
        return train_ds, val_ds

    @staticmethod
    def _swap_paired_arms(index: list[dict]) -> list[dict]:
        """Swap ``primary_path``↔``target_path`` (+ paired field/contrast
        labels) per record — the producer half of ``bidirectional_mode``.

        The paired ULF/HF manifest stores ``primary_path``=ULF (the default
        model INPUT) and ``target_path``=HF. ``hf_to_ulf`` routes the **HF**
        arm into the input and the **ULF** arm into the target — a genuine
        HF→ULF *translation* direction (for bidirectional testing), NOT an
        autoencoder (use ``hf_to_hf`` for that; see ``_autoencode_field``).
        Raises if a record carries no ``target_path`` to swap against, rather
        than silently no-op'ing the knob (CLAUDE.md #9/#15).
        """
        swapped: list[dict] = []
        for rec in index:
            if not rec.get("target_path"):
                raise ValueError(
                    "bidirectional_mode='hf_to_ulf' requires every paired record to "
                    "carry a 'target_path' to swap into the input arm; record "
                    f"{rec.get('file_id', rec.get('primary_path', '?'))} has none."
                )
            r = dict(rec)
            r["primary_path"], r["target_path"] = (
                rec["target_path"],
                rec["primary_path"],
            )
            if "volume" in r:
                r["volume"], r["target_volume"] = rec.get("target_volume"), rec["volume"]
            for a, b in (
                ("input_field", "target_field"),
                ("input_contrast", "target_contrast"),
            ):
                if a in r and b in r:
                    r[a], r[b] = rec.get(b), rec.get(a)
            swapped.append(r)
        return swapped

    @staticmethod
    def _autoencode_field(index: list[dict], *, arm: str) -> list[dict]:
        """Rewrite each record to autoencode ONE field — the consumer of the
        ``hf_to_hf`` / ``ulf_to_ulf`` modes.

        Drops the opposite arm by clearing ``target_path`` to ``None`` so the
        subject builder takes its self-supervised branch (``target =
        primary_tensor``) → ``input ≡ target`` by construction. This is the real
        guard that a stage-1 VAE reconstructs a single field cleanly; a
        translation direction would instead train ``Dec(Enc(x)) → y`` — a
        degradation network — whenever the two arms share a spatial shape.

        ``arm='target'`` (``hf_to_hf``): promote ``target_path`` (HF) into
        ``primary_path`` so the model INPUT is HF; **raises** if a record has no
        ``target_path`` (an HF autoencoder must be fed HF; a ULF-only record
        cannot supply it, and silently skipping is #9/#16). ``arm='primary'``
        (``ulf_to_ulf``): keep ``primary_path`` (ULF). No raise.
        """
        if arm not in ("primary", "target"):
            raise ValueError(f"_autoencode_field: arm must be 'primary'|'target', got {arm!r}.")
        out: list[dict] = []
        for rec in index:
            r = dict(rec)
            if arm == "target":
                if not rec.get("target_path"):
                    raise ValueError(
                        "bidirectional_mode='hf_to_hf' requires every record to "
                        "carry a 'target_path' (the HF field to autoencode); record "
                        f"{rec.get('file_id', rec.get('primary_path', '?'))} has "
                        "none. Feed a split whose records are HF-paired."
                    )
                r["primary_path"] = rec["target_path"]
                for a, b in (
                    ("volume", "target_volume"),
                    ("input_field", "target_field"),
                    ("input_contrast", "target_contrast"),
                ):
                    if b in r:
                        r[a] = rec.get(b)
            r["target_path"] = None
            for k in ("target_field", "target_contrast", "target_volume"):
                r.pop(k, None)
            out.append(r)
        return out

    @staticmethod
    def _create_nifti_universal(
        config, train_index, val_index, train_tfm, val_tfm, *, sides=BuildSides.BOTH
    ):
        train_index, val_index = stage_records(
            config.staging, config.dataset_type, train_index, val_index,
            built=sides.built,
        )  # fmt: skip
        # Aliases are folded before dispatch, so only the canonical name reaches here.
        route = config.dataset_type
        paired_strategy = "nifti" if reads_paired_manifest(config) else None
        if paired_strategy is None:
            refuse_ignored_targets(route, train_index, val_index)

        # Honor ``bidirectional_mode`` for paired NIfTI (#15). Previously ONLY
        # the ``contrast_aware_paired`` path read this knob, so paired-NIfTI
        # arms that set ``hf_to_ulf`` (the stage-1 LDM VAEs — to autoencode the
        # HF arm) silently kept ULF as the input and trained ULF→HF instead.
        # Swap the arms here so the advertised knob is not inert.
        if paired_strategy is not None:
            from spectramr.data.index.contrast_records import _VALID_BIDIRECTIONAL_MODES

            mode = config.pairing.bidirectional_mode
            if mode not in _VALID_BIDIRECTIONAL_MODES:
                raise ValueError(
                    f"bidirectional_mode={mode!r} is not recognised "
                    f"(allowed: {sorted(_VALID_BIDIRECTIONAL_MODES)})."
                )
            if mode == "hf_to_ulf":
                train_index = DatasetInstantiator._swap_paired_arms(train_index)
                val_index = DatasetInstantiator._swap_paired_arms(val_index)
                logger.info(
                    "[DATASET] nifti_paired bidirectional_mode=hf_to_ulf → "
                    "swapped primary↔target so the model INPUT is the HF arm"
                )
            elif mode == "hf_to_hf":
                train_index = DatasetInstantiator._autoencode_field(train_index, arm="target")
                val_index = DatasetInstantiator._autoencode_field(val_index, arm="target")
                logger.info(
                    "[DATASET] nifti_paired bidirectional_mode=hf_to_hf → "
                    "autoencode HF (input≡target=HF; ULF arm dropped)"
                )
            elif mode == "ulf_to_ulf":
                train_index = DatasetInstantiator._autoencode_field(train_index, arm="primary")
                val_index = DatasetInstantiator._autoencode_field(val_index, arm="primary")
                logger.info(
                    "[DATASET] nifti_paired bidirectional_mode=ulf_to_ulf → "
                    "autoencode ULF (input≡target=ULF; HF arm dropped)"
                )

        # Contrast conditioning (#15): thread the per-arm contrast_map so the
        # dataset stamps a ``contrast_idx`` on each sample and FiLM /
        # contrast-guidance actually fires. Gated on ``multi_contrast.enabled``
        # so contrast-agnostic arms (ulf_physics, unpaired_ulf) stay untouched —
        # emitting the schema-default {T1,T2,FLAIR,PD} map on them would RAISE on
        # the manifest's T1w/T2w/ADC tags.
        contrast_map = None
        mc = getattr(config, "multi_contrast", None)
        if mc is not None and getattr(mc, "enabled", False):
            contrast_map = getattr(mc, "contrast_map", None) or None

        # Field conditioning (#15): the paired ULF task is a fixed 64mT->3T translation, so the
        # target field is a config constant, stamped only when exposed and set (field-agnostic
        # arms leave mrixfields.target_field None and are untouched).
        target_field_strength = None
        if getattr(config.expose, "field_strength_target", True):
            target_field_strength = getattr(config.mrixfields, "target_field", None)

        dataset_cls = PLANE.dataset("UniversalMRIDataset")
        train_ds = _built_or_refused(dataset_cls, sides.train)(
            index=train_index,
            io_strategy="nifti",
            paired_io_strategy=paired_strategy,
            transform=train_tfm,
            load_sensitivity=False,
            contrast_map=contrast_map,
            target_field_strength=target_field_strength,
            record_field_strength=config.expose.field_strength,
            route=route,
        )
        val_ds = _built_or_refused(dataset_cls, sides.val)(
            index=val_index,
            io_strategy="nifti",
            paired_io_strategy=paired_strategy,
            transform=val_tfm,
            load_sensitivity=False,
            contrast_map=contrast_map,
            target_field_strength=target_field_strength,
            record_field_strength=config.expose.field_strength,
            route=route,
        )
        logger.info(f"[DATASET] NIFTI UniversalMRIDataset (paired={paired_strategy is not None})")

        # Per-slice / thin-slab sampling (#15 knob): a model fed a whole
        # [C,H,W,D] volume crashes (2D conv2d) or OOMs (3D conv over all D
        # slices). When data.slice_2d is set, wrap each volumetric dataset so a
        # sample is a depth-K window (K = patch_size depth: 1 = pure 2D slice
        # for a spatial_dims=2 model, >1 = a thin slab for a 3D slab model).
        # batch_size=1 = one window (gradient-light → no OOM). The stage-1 LDM
        # VAEs (autoencode 3D HF volumes) need this.
        if config.sampling.enable_slice_2d:
            slab_cls = PLANE.dataset("SliceVolumeDataset")
            patch = declared_patch_size(config.sampling, "slab-mode dataset creation")
            slab_depth = int(patch[2]) if patch and len(patch) >= 3 and int(patch[2]) >= 1 else 1
            cache_size = int(getattr(config, "slice_cache_size", 2) or 2)
            # Train re-draws augmentation per epoch; a resident volume would freeze it.
            train_ds = _built_or_none(slab_cls, sides.train)(
                train_ds,
                slab_depth=slab_depth,
                cache_size=cache_size,
                canonicalize_axes=layout_for(route).guesses_slice_axis,
                redraw=bool(config.augmentation.enabled),
            )
            val_ds = _built_or_none(slab_cls, sides.val)(
                val_ds,
                slab_depth=None if config.sampling.val_whole_volume else slab_depth,
                min_depth=slab_depth,
                cache_size=cache_size,
                canonicalize_axes=layout_for(route).guesses_slice_axis,
            )
            logger.info(
                "[DATASET] slice_2d=True → wrapped in SliceVolumeDataset "
                "(slab_depth=%d from patch_size; validation %s)",
                slab_depth,
                "whole volumes" if config.sampling.val_whole_volume else "windows",
            )

        return train_ds, val_ds

    @staticmethod
    def _refuse_image_domain_crop(config, route: str) -> None:
        """Only the fastMRI/universal loader reads ``image_domain_crop_or_pad``."""
        size = config.processing.image_domain_crop_or_pad
        if size is not None:
            raise ValueError(
                f"data.processing.image_domain_crop_or_pad={list(size)} is served only "
                f"by the fastMRI/universal k-space loader, but this arm routes to "
                f"{route!r}, which would ignore it. Remove the knob or use "
                "dataset_type 'kspace' / 'fastmri_kspace'."
            )

    @staticmethod
    def _create_fastmri_universal(
        config,
        train_idx,
        val_idx,
        train_tfm,
        val_tfm,
        load_sens,
        num_virtual_coils=4,
        *,
        sides=BuildSides.BOTH,
    ):
        """The fastMRI k-space route; ``num_virtual_coils`` is the declared virtual-coil count."""
        dataset_cls = PLANE.dataset("UniversalMRIDataset")
        # Before any loader exists, so a worker only opens a finished node-local copy.
        train_idx, val_idx = stage_records(
            config.staging, "kspace", train_idx, val_idx, built=sides.built
        )
        svd_cal = getattr(config.coils, "svd_calibration_lines", None)
        plan = DatasetInstantiator._coil_plan_for(config)
        loader_mode, obeyed = plan.handoff("kspace")
        if loader_mode != plan.mode and any(r.get("target_path") for r in (*train_idx, *val_idx)):
            raise ValueError(
                "coils.processing_mode 'rss_image' with loader masking serves every coil to "
                "the chain, which combines its k-space keys after the mask; a separate "
                "image-domain target_path would be combined as k-space. Serve the target "
                "from the same k-space file, or drop the loader mask."
            )
        # Without the map no sample carries ``contrast_idx`` and a multi-contrast
        # generator trains unconditioned with no error; records get ``contrast``
        # from the h5 ``acquisition`` attribute (regenerate_cluster_manifests.py).
        mc = config.multi_contrast
        contrast_map = (mc.contrast_map or None) if mc.enabled else None
        # Refuses a missing validation map on a train_only build too.
        val_map_source = DatasetInstantiator._kept_measurement_maps(config, val_idx)
        train_ds = _built_or_refused(dataset_cls, sides.train)(
            index=train_idx,
            io_strategy="fastmri_h5",
            transform=train_tfm,
            load_sensitivity=load_sens,
            coil_processing_mode=loader_mode,
            num_virtual_coils=num_virtual_coils,
            svd_calibration_lines=svd_cal,
            coil_plan=obeyed,
            normalize_kspace=config.processing.enable_kspace_normalization,
            kspace_percentile=config.processing.kspace_percentile,
            log_scaling=config.processing.enable_log_scaling,
            image_domain_crop_or_pad=config.processing.image_domain_crop_or_pad,
            contrast_map=contrast_map,
            record_field_strength=config.expose.field_strength,
            domain_mix=config.domain.file_mix,
        )
        val_ds = _built_or_refused(dataset_cls, sides.val)(
            index=val_idx,
            io_strategy="fastmri_h5",
            transform=val_tfm,
            load_sensitivity=load_sens,
            coil_processing_mode=loader_mode,
            num_virtual_coils=num_virtual_coils,
            svd_calibration_lines=svd_cal,
            coil_plan=obeyed,
            normalize_kspace=config.processing.enable_kspace_normalization,
            kspace_percentile=config.processing.kspace_percentile,
            log_scaling=config.processing.enable_log_scaling,
            image_domain_crop_or_pad=config.processing.image_domain_crop_or_pad,
            contrast_map=contrast_map,
            record_field_strength=config.expose.field_strength,
            coil_map_source=val_map_source,
            domain_mix=config.domain.file_mix,
        )
        logger.info("[DATASET] FastMRI UniversalMRIDataset")
        site_kw = {"site_file_name_pattern": config.split.site_file_name_pattern}
        return tag_splits_with_groups(
            config.groups, train_ds, val_ds, train_idx, val_idx, universal_sample_paths, **site_kw
        )

    @staticmethod
    def _kept_measurement_maps(config, val_idx):
        """The validation set's ``data.coil_maps_root`` reader under ``coils.keep_measurement``.

        Built once here, staged like the records, and refused now if a validation scan has
        no map file, rather than at its first sample.
        """
        if config.coils.keep_measurement == "off":
            return None
        from spectramr.data.index.m4raw_identity import check_store_file_id
        from spectramr.data.index.path_resolver import PathResolver
        from spectramr.data.m4raw.coil_map_source import CoilMapSource
        from spectramr.data.m4raw.coil_maps import map_key

        file_ids = [
            check_store_file_id(r.get("file_id") or Path(r["primary_path"]).stem) for r in val_idx
        ]
        (root,) = stage_roots(
            config.staging,
            "kspace",
            [PathResolver.resolve(config.coil_maps_root)],
            names={f"{map_key(fid)}.pt" for fid in file_ids},
        )
        source = CoilMapSource.declared(
            root,
            config.coil_maps_missing,
            recipe=config.coil_maps_recipe,
            acs_size=config.coil_maps_acs_size,
        )
        source.refuse_absent_maps(file_ids)
        logger.info(
            "[DATASET] keep_measurement=%s: validation maps from %s (%d scans)",
            config.coils.keep_measurement,
            root,
            len(file_ids),
        )
        return source

    @staticmethod
    def _create_preprocessed_dataset(config, train_tfm, val_tfm):
        from spectramr.data.index.path_resolver import PathResolver

        preprocessing_dir = config.source.preprocessing_dir or config.source.root
        if not preprocessing_dir:
            raise ValueError(
                "dataset_type='preprocessed' requires 'preprocessing_dir' or 'data_root' "
                "pointing to a *_image/ preprocessing output directory."
            )
        preprocessing_dir = PathResolver.resolve(preprocessing_dir)
        # The whole *_image/ tree: the artifact subdirectories are found by globbing it.
        (preprocessing_dir,) = stage_roots(config.staging, "preprocessed", [preprocessing_dir])

        kwargs = {
            "output_dir": preprocessing_dir,
            # task_type is not part of DataConfigSchema — read defensively
            # so the preprocessed-dataset path also works with the leaner
            # data schema used by tests and minimal configs.
            "task_type": getattr(config, "task_type", "reconstruction"),
            "output_domain": config.domain.output,
            "graph_type": config.domain.graph_type,
            "load_coil_sensitivity": True,
            "load_statistics": True,
            "contrasts": config.pairing.contrasts,
            "sessions": config.pairing.sessions,
            "input_artifact": config.domain.input_artifact,
            "target_artifact": config.domain.target_artifact,
            "target_contrasts": config.pairing.target_contrasts,
            "target_sessions": config.pairing.target_sessions,
            "split_seed": DatasetInstantiator._partition_seed(config),
        }

        dataset_cls = PLANE.dataset("PreprocessedMRIDataset")
        train_ds = dataset_cls(transform=train_tfm, split="train", **kwargs)
        val_ds = dataset_cls(transform=val_tfm, split="val", **kwargs)

        logger.info(f"[DATASET] Preprocessed: {len(train_ds)} train, {len(val_ds)} val")
        return train_ds, val_ds

    @staticmethod
    def _create_synthetic_dataset(config, train_tfm, val_tfm):
        logger.warning("[DATASET] ⚠️ SYNTHETIC DATASET SELECTED - FOR TESTING ONLY!")
        from spectramr.data.plane.datasets.generated_routes import synthetic_datasets

        return synthetic_datasets(config, train_tfm, val_tfm)

    @staticmethod
    def _create_pde_synthetic_dataset(config, train_tfm, val_tfm):
        """Build train/val PDE benchmark datasets (Burgers / Darcy).

        The PDE problem is selected by ``config.pde_problem`` which
        the v6.0 schema accepts as a free-form string in
        ``data.extra``-style fields. Defaults: ``problem='burgers_1d'``,
        ``resolution`` derived from ``patch_size[0]``, ``n_samples=1000``. Item seeds derive
        from the split root of the ``SeedPlan`` the build passes, so they hold across ``run.seed``.
        """
        from spectramr.data.plane.datasets.generated_routes import pde_datasets
        from spectramr.data.plane_spec.family_options import pde_run_seed

        # The split (count from num_synthetic_samples, resolution from patch_size[0]) is the
        # spec's too.
        run_seed = pde_run_seed(DatasetInstantiator._require_seed_plan("pde_synthetic"))
        return pde_datasets(config, run_seed, train_tfm, val_tfm)

    @staticmethod
    def _create_m4raw_triplet(config, train_tfm, val_tfm):
        """Registered M4Raw T1/T2/FLAIR triplets; the registration trees are the index.

        Transforms are not applied: the triplet is already in noise units, and an
        intensity transform would put back the per-image scale the noise units remove.
        """
        from spectramr.data.plane_spec.family_options import (
            m4raw_triplet_source,
            m4raw_triplet_views,
        )
        from spectramr.data.staging.plane_sources import RAW_REPETITION_TRIPLETS

        source = m4raw_triplet_source(config)
        block = config.m4raw_triplet
        raw_src = block.raw_repetition_root
        staged = stage_roots(
            config.staging,
            "m4raw_triplet",
            [block.t2_registered_root, block.flair_registered_root]
            + ([raw_src] if raw_src is not None else []),
        )
        roots = (staged[0], staged[1])
        raw_root = staged[2] if raw_src is not None else None
        if source == RAW_REPETITION_TRIPLETS:
            rep = PLANE.dataset("M4RawRepetitionTripletDataset")
            raw = raw_root
            return (
                rep(*roots, raw, block.train_split, deterministic=False),
                rep(*roots, raw, block.val_split, deterministic=True),
            )
        build = PLANE.dataset("M4RawTripletDataset")
        train, val = (m4raw_triplet_views(config, deterministic=d) for d in (False, True))
        if train is None:
            return build(*roots, block.train_split), build(*roots, block.val_split)
        return (
            build(*roots, block.train_split, views=train),
            build(*roots, block.val_split, views=val),
        )

    @staticmethod
    def _create_quantitative_dataset(config, train_tfm, val_tfm):
        """Build train/val quantitative parameter-map datasets (Phase 4b).

        Activated by ``dataset_type='quantitative'`` AND
        ``data.quantitative.enabled=true``. Splits a BIDS-style directory
        into train/val by the standard ``validation_split`` fraction.

        The :class:`QuantitativeMapDataset` yields a TorchIO Subject with
        an ``input`` ScalarImage stacking all declared input contrasts plus
        one ScalarImage per declared target map.
        """
        from spectramr.data.index.quantitative_index import (
            build_quantitative_index,
        )
        from spectramr.data.index.scan_records import check_scan_values
        from spectramr.data.index.susceptibility_records import check_whole_volume_patch

        quant_cfg = getattr(config, "quantitative", None)
        if quant_cfg is None or not quant_cfg.enabled:
            raise ValueError(
                "dataset_type='quantitative' requires data.quantitative.enabled=true "
                "and a non-empty data.quantitative.target_maps."
            )

        target_maps = list(quant_cfg.target_maps)
        # Non-BIDS corpora (e.g. cluster NIST-MRF) provide a committed-generator
        # manifest via data.index_path; the loader consumes it instead of the
        # BIDS globber. BIDS trees leave index_path unset and glob data_root.
        manifest_path = config.source.index_path
        index = build_quantitative_index(
            data_root=config.source.root,
            target_maps=target_maps,
            manifest_path=manifest_path,
        )
        if not index:
            raise FileNotFoundError(
                f"Quantitative index empty under data_root={config.source.root}. "
                f"Expected BIDS-style sub-*/anat/sub-*_T1w.nii.gz layout with "
                f"sibling parameter maps named *_T1map.nii.gz, *_T2map.nii.gz, etc."
            )
        check_whole_volume_patch(quant_cfg, index, config.sampling.patch_size)
        check_scan_values(config.acquisition_metadata, index)

        if config.split.scores_every_record:
            # A fit trains nothing, so every record is scored; the split owner refuses 1.
            train_index, val_index = [], list(index)
        else:
            train_index, val_index = ManifestLoader.split_records(
                index, config, DatasetInstantiator._partition_seed(config)
            )
        # Staged after the split, in one call, so train and validation copy together.
        train_index, val_index = stage_records(config.staging, "quantitative", train_index, val_index)

        logger.info(
            "[DATASET] Quantitative — maps=%s n_train=%d n_val=%d",
            target_maps,
            len(train_index),
            len(val_index),
        )

        dataset_cls = PLANE.dataset("QuantitativeMapDataset")
        train_ds = dataset_cls(
            index=train_index,
            quantitative_config=quant_cfg,
            transform=train_tfm,
        )
        val_ds = dataset_cls(
            index=val_index,
            quantitative_config=quant_cfg,
            transform=val_tfm,
        )
        return train_ds, val_ds

    @staticmethod
    def _create_cine_dataset(config, train_tfm, val_tfm):
        """Build train/val cine 4D datasets (Phase 4c).

        Activated by ``dataset_type='cine'`` AND
        ``data.temporal.enabled=true``. Splits by ``validation_split``.
        """
        from spectramr.data.index.cine_index import build_cine_index

        temporal_cfg = getattr(config, "temporal", None)
        if temporal_cfg is None or not temporal_cfg.enabled:
            raise ValueError("dataset_type='cine' requires data.temporal.enabled=true.")

        # Frames occupy the TorchIO channel slot, so volumes that disagree on
        # frame count cannot be stacked -- torchio's collate raises
        # "stack expects each tensor to be equal size" from inside the loader,
        # naming neither cine nor the knob. Say it here instead, while the
        # config that caused it is still in hand.
        batch_size = config.loader.batch_size
        if batch_size > 1 and temporal_cfg.total_frames is None:
            raise ValueError(
                f"dataset_type='cine' with loader.batch_size={batch_size} "
                "requires temporal.total_frames. Cine folds frames into the "
                "channel axis, so volumes with different frame counts cannot "
                "be stacked. This is a declaration requirement, not a claim "
                "your cohort is heterogeneous: the builder cannot know without "
                "opening every volume, so it asks you to assert uniformity and "
                "then enforces it (the dataset raises on the first volume that "
                "disagrees with the declared count). Set temporal.total_frames, "
                "or set loader.batch_size: 1, which serves a mixed cohort fine. "
                "Windowing every draw to frames_per_window would lift the "
                "restriction entirely -- temporal windowing is not implemented "
                "yet (#778)."
            )

        index = build_cine_index(
            data_root=config.source.root,
            glob_pattern=temporal_cfg.glob_pattern,
            target_suffix=temporal_cfg.target_suffix,
        )
        if not index:
            raise FileNotFoundError(
                f"Cine index empty under data_root={config.source.root} for "
                f"temporal.glob_pattern={temporal_cfg.glob_pattern!r}. "
                "Widen the pattern or check the root."
            )

        train_index, val_index = ManifestLoader.split_records(
            index, config, DatasetInstantiator._partition_seed(config)
        )
        # Staged after the split, in one call, so train and validation copy together.
        train_index, val_index = stage_records(config.staging, "cine", train_index, val_index)

        logger.info(
            "[DATASET] Cine 4D — target_source=%s target_suffix=%s "
            "glob_pattern=%s frames_per_window=%d (declarative: sampler "
            "unwired) frame_axis=%d n_train=%d n_val=%d",
            temporal_cfg.target_source,
            temporal_cfg.target_suffix,
            temporal_cfg.glob_pattern,
            temporal_cfg.frames_per_window,
            temporal_cfg.frame_axis,
            len(train_index),
            len(val_index),
        )

        dataset_cls = PLANE.dataset("CineMRIDataset")
        train_ds = dataset_cls(index=train_index, temporal_config=temporal_cfg, transform=train_tfm)
        val_ds = dataset_cls(index=val_index, temporal_config=temporal_cfg, transform=val_tfm)
        return train_ds, val_ds

    @staticmethod
    def _create_bart_dataset(config, train_tfm, val_tfm):
        """Build train/val BART k-space datasets (spec E2).

        Activated by ``dataset_type='bart_kspace'`` AND ``data.bart.enabled=true``.
        Reads the validated ``data.bart`` block (closing pitfall #15 — the knob is
        consumed here) and splits by ``validation_split``.
        """
        from spectramr.data.builders.manifest_index import build_index_from_manifest
        from spectramr.data.index.bart_index import build_bart_index
        from spectramr.data.plane_spec.bart_options import bart_block

        bart_cfg = bart_block(config)

        # Mechanism A: when an experiment selects the dataset via a populated
        # external manifest (data.index_path), build the index from its records[]
        # — index_path is then a read knob (pitfall #15). Otherwise glob data_root.
        if config.source.index_path:
            # F3: honour data.bart.file_pattern on the manifest branch too — a
            # mixed-acquisition manifest otherwise loads radial siblings into a
            # Cartesian arm and crashes the canonicalizer (pitfall #15).
            index = build_index_from_manifest(
                config.source.index_path, "bart", file_pattern=bart_cfg.file_pattern
            )
        else:
            index = build_bart_index(
                data_root=config.source.root, file_pattern=bart_cfg.file_pattern
            )
        if not index:
            raise FileNotFoundError(
                f"BART index empty under data_root={config.source.root} "
                f"(file_pattern={bart_cfg.file_pattern!r}). "
                "Expected BART .cfl/.hdr pairs (excluding *_traj.cfl)."
            )

        train_index, val_index = ManifestLoader.split_records(
            index, config, DatasetInstantiator._partition_seed(config)
        )
        train_index, val_index = stage_stems(config.staging, "bart_kspace", train_index, val_index)

        logger.info(
            "[DATASET] BART k-space — sampling=%s n_roles=%d n_train=%d n_val=%d",
            bart_cfg.sampling,
            len(bart_cfg.bart_dim_map),
            len(train_index),
            len(val_index),
        )

        dataset_cls = PLANE.dataset("BartKspaceDataset")
        train_ds = dataset_cls(index=train_index, bart_config=bart_cfg, transform=train_tfm)
        val_ds = dataset_cls(index=val_index, bart_config=bart_cfg, transform=val_tfm)
        return train_ds, val_ds

    @staticmethod
    def _create_bids_paired_dataset(config, train_tfm, val_tfm):
        """Build train/val BIDS paired-field datasets (spec E5).

        Activated by ``dataset_type='bids_paired'`` AND
        ``data.bids_paired.enabled=true``. Reads the validated ``data.bids_paired``
        block (closing pitfall #15) and splits by ``validation_split``.
        """
        from spectramr.data.index.bids_paired_index import build_bids_paired_index

        bids_cfg = getattr(config, "bids_paired", None)
        if bids_cfg is None or not bids_cfg.enabled:
            raise ValueError("dataset_type='bids_paired' requires data.bids_paired.enabled=true.")

        index = build_bids_paired_index(
            data_root=config.source.root,
            low_field_dir=bids_cfg.low_field_dir,
            high_field_dir=bids_cfg.high_field_dir,
            contrasts=tuple(bids_cfg.contrasts),
        )
        if not index:
            raise FileNotFoundError(
                f"BIDS paired index empty under data_root={config.source.root} "
                f"(low='{bids_cfg.low_field_dir}', high='{bids_cfg.high_field_dir}', "
                f"contrasts={bids_cfg.contrasts}). No (subject, contrast) pairs found."
            )

        train_index, val_index = ManifestLoader.split_records(
            index, config, DatasetInstantiator._partition_seed(config)
        )
        # Staged after the split, in one call, so train and validation copy together.
        train_index, val_index = stage_records(config.staging, "bids_paired", train_index, val_index)

        logger.info(
            "[DATASET] BIDS paired — low=%s high=%s n_pairs=%d n_train=%d n_val=%d",
            bids_cfg.low_field_dir,
            bids_cfg.high_field_dir,
            len(index),
            len(train_index),
            len(val_index),
        )

        dataset_cls = PLANE.dataset("BidsPairedDataset")
        train_ds = dataset_cls(index=train_index, transform=train_tfm)
        val_ds = dataset_cls(index=val_index, transform=val_tfm)
        return train_ds, val_ds

    @staticmethod
    def _create_png_paired_dataset(config, train_tfm, val_tfm):
        """Build train/val paired-PNG super-resolution datasets (brats_sr).

        Activated by ``dataset_type='png_paired'`` AND
        ``data.png_paired.enabled=true``. Reads the validated ``data.png_paired``
        block (closing pitfall #15) and splits by ``validation_split``.
        """
        from spectramr.data.index.png_paired_index import build_png_paired_index

        png_cfg = getattr(config, "png_paired", None)
        if png_cfg is None or not png_cfg.enabled:
            raise ValueError("dataset_type='png_paired' requires data.png_paired.enabled=true.")

        index = build_png_paired_index(
            data_root=config.source.root,
            lr_dir=png_cfg.lr_dir,
            hr_dir=png_cfg.hr_dir,
            lesion_dir=png_cfg.lesion_dir,
        )
        if not index:
            raise FileNotFoundError(
                f"PNG-paired index empty under data_root={config.source.root} "
                f"(lr='{png_cfg.lr_dir}', hr='{png_cfg.hr_dir}'). No common "
                "LR/HR filenames found."
            )

        train_index, val_index = ManifestLoader.split_records(
            index, config, DatasetInstantiator._partition_seed(config)
        )
        # Staged after the split, in one call, so train and validation copy together.
        train_index, val_index = stage_records(config.staging, "png_paired", train_index, val_index)

        logger.info(
            "[DATASET] PNG paired SR — lr=%s hr=%s n_pairs=%d n_train=%d n_val=%d",
            png_cfg.lr_dir,
            png_cfg.hr_dir,
            len(index),
            len(train_index),
            len(val_index),
        )

        dataset_cls = PLANE.dataset("PngPairedDataset")
        train_ds = dataset_cls(index=train_index, transform=train_tfm)
        val_ds = dataset_cls(index=val_index, transform=val_tfm)
        return train_ds, val_ds

    @staticmethod
    def _create_field_ref_dataset(config, train_tfm, val_tfm):
        """Build train/val NIfTI field-reference datasets (kasper / traveling_heads).

        Activated by ``dataset_type='field_ref'`` AND ``data.field_ref.enabled=true``.
        Reads the validated ``data.field_ref`` block (closing pitfall #15) and splits
        by ``validation_split``.
        """
        from spectramr.data.index.field_ref_index import build_field_ref_index

        fr_cfg = getattr(config, "field_ref", None)
        if fr_cfg is None or not fr_cfg.enabled:
            raise ValueError("dataset_type='field_ref' requires data.field_ref.enabled=true.")

        index = build_field_ref_index(
            data_root=config.source.root,
            anatomy_glob=fr_cfg.anatomy_glob,
            b0_map=fr_cfg.b0_map,
            b1_map=fr_cfg.b1_map,
        )
        train_index, val_index = ManifestLoader.split_records(
            index, config, DatasetInstantiator._partition_seed(config)
        )
        # Staged after the split, in one call, so train and validation copy together.
        train_index, val_index = stage_records(config.staging, "field_ref", train_index, val_index)

        logger.info(
            "[DATASET] NIfTI field-ref — n_anatomy=%d b0=%s b1=%s n_train=%d n_val=%d",
            len(index),
            fr_cfg.b0_map,
            fr_cfg.b1_map,
            len(train_index),
            len(val_index),
        )

        dataset_cls = PLANE.dataset("FieldRefDataset")
        train_ds = dataset_cls(index=train_index, transform=train_tfm)
        val_ds = dataset_cls(index=val_index, transform=val_tfm)
        return train_ds, val_ds

    @staticmethod
    def _create_fmri_dataset(config, train_tfm, val_tfm):
        """Build train/val 4-D BOLD datasets (the temporal route).

        Activated by ``dataset_type='fmri'`` AND ``data.fmri.enabled=true``.
        Reads the validated ``data.fmri`` block (pitfall #15 -- ``tr_seconds``
        and ``phase_encode_axis`` were previously constructor defaults with no
        config route at all) and splits by ``validation_split``.
        """
        from spectramr.data.index.fmri_index import build_fmri_index

        fmri_cfg = getattr(config, "fmri", None)
        if fmri_cfg is None or not fmri_cfg.enabled:
            raise ValueError("dataset_type='fmri' requires data.fmri.enabled=true.")

        index = build_fmri_index(data_root=config.source.root, glob_pattern=fmri_cfg.volume_glob)
        train_index, val_index = ManifestLoader.split_records(
            index, config, DatasetInstantiator._partition_seed(config)
        )
        # Staged after the split, in one call, so train and validation copy together.
        train_index, val_index = stage_records(config.staging, "fmri", train_index, val_index)

        logger.info(
            "[DATASET] 4-D BOLD — n_volumes=%d tr=%.3fs pe_axis=%d n_train=%d n_val=%d",
            len(index),
            fmri_cfg.tr_seconds,
            fmri_cfg.phase_encode_axis,
            len(train_index),
            len(val_index),
        )

        common = {
            "tr_seconds": fmri_cfg.tr_seconds,
            "phase_encode_axis": fmri_cfg.phase_encode_axis,
            # Forwarded, not defaulted: the dataset REFUSES an undeclared pairing
            # rather than cloning input into target (#739 / the fMRI backlog #2).
            "target_source": fmri_cfg.target_source,
            "target_suffix": fmri_cfg.target_suffix,
        }
        dataset_cls = PLANE.dataset("FMRIBoldSeriesDataset")
        train_ds = dataset_cls(train_index, transform=train_tfm, **common)
        val_ds = dataset_cls(val_index, transform=val_tfm, **common)
        return train_ds, val_ds

    @staticmethod
    def _create_oracle_bssfp_dataset(config, train_tfm, val_tfm):
        """Build train/val oracle_bssfp datasets (phase-cycled bSSFP + real Hz B0).

        Activated by ``dataset_type='oracle_bssfp'`` AND
        ``data.oracle_bssfp.enabled=true``. Reads the validated ``data.oracle_bssfp``
        block (pitfall #15) and splits by ``validation_split``.
        """
        from spectramr.data.builders.manifest_index import build_index_from_manifest
        from spectramr.data.index.oracle_bssfp_index import build_oracle_bssfp_index
        from spectramr.data.plane_spec.family_options import oracle_bssfp_block

        ob_cfg = oracle_bssfp_block(config)

        # Mechanism A — manifest records pair each stack with the shared b0_map
        # (from the sub-block); otherwise glob data_root.
        if config.source.index_path:
            index = build_index_from_manifest(
                config.source.index_path, "oracle_bssfp", oracle_b0_map=ob_cfg.b0_map
            )
        else:
            index = build_oracle_bssfp_index(
                data_root=config.source.root,
                stack_glob=ob_cfg.stack_glob,
                b0_map=ob_cfg.b0_map,
            )
        train_index, val_index = ManifestLoader.split_records(
            index, config, DatasetInstantiator._partition_seed(config)
        )
        # Staged after the split, in one call, so train and validation copy together.
        train_index, val_index = stage_records(config.staging, "oracle_bssfp", train_index, val_index)

        logger.info(
            "[DATASET] oracle_bssfp — n_stacks=%d b0=%s n_train=%d n_val=%d",
            len(index),
            ob_cfg.b0_map,
            len(train_index),
            len(val_index),
        )

        dataset_cls = PLANE.dataset("OracleBssfpDataset")
        train_ds = dataset_cls(index=train_index, transform=train_tfm)
        val_ds = dataset_cls(index=val_index, transform=val_tfm)
        return train_ds, val_ds

    @staticmethod
    def _create_ismrmrd_dataset(config, train_tfm, val_tfm):
        """Build train/val ISMRMRD measured-trajectory datasets (kasper spiral).

        Activated by ``dataset_type='ismrmrd_kspace'`` AND
        ``data.ismrmrd.enabled=true``. Reads the validated ``data.ismrmrd`` block
        (closing pitfall #15) and splits by ``validation_split``.
        """
        import fnmatch

        from spectramr.data.builders.manifest_index import build_index_from_manifest
        from spectramr.data.index.ismrmrd_index import build_ismrmrd_index

        ism_cfg = getattr(config, "ismrmrd", None)
        if ism_cfg is None or not ism_cfg.enabled:
            raise ValueError("dataset_type='ismrmrd_kspace' requires data.ismrmrd.enabled=true.")

        exclude_glob = ism_cfg.nominal_file_glob if ism_cfg.emit_paired_trajectory else None
        # Mechanism A — manifest records, with the same nominal-file exclusion the
        # glob path applies (auxiliary nominal files are resolved per measured file,
        # never reconstructed as standalone samples); otherwise glob data_root.
        if config.source.index_path:
            index = build_index_from_manifest(config.source.index_path, "ismrmrd")
            if exclude_glob:
                index = [p for p in index if not fnmatch.fnmatch(Path(p).name, exclude_glob)]
        else:
            index = build_ismrmrd_index(data_root=config.source.root, exclude_glob=exclude_glob)
        if not index:
            raise FileNotFoundError(
                f"ISMRMRD index empty under data_root={config.source.root} "
                "(expected .mrd / .h5 files)."
            )

        train_index, val_index = ManifestLoader.split_records(
            index, config, DatasetInstantiator._partition_seed(config)
        )

        # The nominal sibling is resolved here, in place, so an ambiguous glob raises as it
        # would in place; each measured file is copied together with its nominal file.
        nominal_glob = ism_cfg.nominal_file_glob if ism_cfg.emit_paired_trajectory else None
        companion = None
        if nominal_glob is not None:
            from spectramr.data.index.file_lookup import resolve_nominal_file

            def companion(p: str) -> list[str]:
                return [resolve_nominal_file(p, nominal_glob)]

        train_index, val_index = stage_paths(
            config.staging, "ismrmrd_kspace", train_index, val_index, companion=companion
        )

        logger.info(
            "[DATASET] ISMRMRD measured-traj — n_files=%d dcf=%s n_train=%d n_val=%d",
            len(index),
            ism_cfg.density_compensation,
            len(train_index),
            len(val_index),
        )

        dataset_cls = PLANE.dataset("IsmrmrdKspaceDataset")
        train_ds = dataset_cls(index=train_index, ismrmrd_config=ism_cfg, transform=train_tfm)
        val_ds = dataset_cls(index=val_index, ismrmrd_config=ism_cfg, transform=val_tfm)
        return train_ds, val_ds

    @staticmethod
    def _create_image_folder_dataset(config, train_tfm, val_tfm):
        logger.info("[DATASET] Loading from folder structure")
        root = Path(stage_roots(config.staging, "image_folder", [config.source.root])[0])
        train_dir = root / "train"
        val_dir = root / "val"

        stock = PLANE.stock

        def load_folder(d: Path):
            if not d.exists():
                return []
            subjects = []
            for p in sorted(d.glob("*")):
                if p.is_file() and p.suffix.lower() in [
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".nii",
                    ".nii.gz",
                ]:
                    subjects.append(
                        stock.Subject(
                            input=stock.ScalarImage(p),
                            target=stock.ScalarImage(p),
                            file_id=p.stem,
                        )
                    )
            return subjects

        train_subjects = load_folder(train_dir)
        if not train_subjects and root.exists():
            train_subjects = load_folder(root)

        val_subjects = load_folder(val_dir)
        if not val_subjects and len(train_subjects) > 1:
            split = int(0.9 * len(train_subjects))
            val_subjects = train_subjects[split:]
            train_subjects = train_subjects[:split]

        train_ds = RecordedSubjectsDataset(
            stock.SubjectsDataset(train_subjects, transform=train_tfm),
            subject_file_records(train_subjects),
        )
        val_ds = RecordedSubjectsDataset(
            stock.SubjectsDataset(val_subjects, transform=val_tfm),
            subject_file_records(val_subjects),
        )
        return train_ds, val_ds

    @staticmethod
    def _create_flow_synthetic(config, train_tfm, val_tfm):
        """Readout slices of the analytic 4D-flow phantom (plain k-space dicts)."""
        from spectramr.data.plane_spec.family_options import flow_synthetic_pair

        del train_tfm, val_tfm  # they do not apply to k-space dicts
        dataset_cls = PLANE.dataset("FlowSyntheticDataset")
        plan = DatasetInstantiator._require_seed_plan("flow_synthetic")
        return flow_synthetic_pair(dataset_cls, config, plan)

    @staticmethod
    def _create_scanner_twin(config, train_tfm, val_tfm):
        """Scheduled training scans and the probe (or held-out) set of the scanner twin."""
        del train_tfm, val_tfm  # they act on image subjects; the route refuses declared ones
        return scanner_twin_datasets(config, DatasetInstantiator._require_seed_plan("scanner_twin"))

    @staticmethod
    def _require_seed_plan(route: str) -> SeedPlan:
        plan = getattr(DatasetInstantiator, "_seed_plan", None)
        if plan is None:
            raise ValueError(f"the {route} route draws a seeded stream: pass seed_plan to create_datasets")
        return plan

    @staticmethod
    def _partition_seed(config: Any) -> int:
        """The seed every route's train/val partition draws from (``split_draw``, ``partition``)."""
        plan = DatasetInstantiator._require_seed_plan(str(config.dataset_type))
        return plan.partition_seed(config.dataset_type)

    @staticmethod
    def _create_npy_slice_dataset(config, train_tfm, val_tfm):
        """Create NPY slice datasets for ULF→HF translation.

        Returns ``(train_dataset, val_dataset)`` — plain datasets, NOT
        DataLoaders: the director builds the plane ``SubjectsLoader``.
        """

        slice_cls = PLANE.dataset("SliceDataset")
        logger.info("[DATASET] Loading NPY slice dataset for ULF→HF translation")
        root = Path(stage_roots(config.staging, "npy_slice", [config.source.root])[0])
        train_dir = root / "train" if (root / "train").exists() else root
        val_dir = root / "val" if (root / "val").exists() else None

        train_ds = slice_cls(
            data_dir=str(train_dir),
            transform=train_tfm,
        )

        if val_dir and val_dir.exists():
            val_ds = slice_cls(
                data_dir=str(val_dir),
                transform=val_tfm,
            )
        else:
            # Split the file list deterministically instead of using
            # torch.utils.data.random_split, which returns a Subset that
            # lacks the dry_iter() method required by the queue.
            all_files = list(train_ds.files)  # already sorted in SliceDataset
            train_files, val_files = ManifestLoader.split_records(
                all_files, config, DatasetInstantiator._partition_seed(config)
            )

            # Rebuild train dataset with the reduced file list
            train_ds = slice_cls(
                file_list=train_files,
                transform=train_tfm,
            )
            val_ds = slice_cls(
                file_list=val_files,
                transform=val_tfm,
            )

        logger.info(f"[DATASET] NPY slice: {len(train_ds)} train, {len(val_ds)} val samples")
        return train_ds, val_ds


# Populate the registry at IMPORT, not lazily on the first ``create_datasets``
# call. A registry that fills only when the pipeline runs is empty to anything
# that merely inspects it -- an audit check, a CLI that lists the servable
# types, a test parametrised over its contents. (That last one bit immediately:
# the first cut of the registry test silently produced
# an EMPTY parameter set and reported a green skip, which is the
# covers-nothing-but-passes shape this repo has been bitten by before.)
# ``register_dataset`` is idempotent for the same callable, so this is safe to
# re-enter.
DatasetInstantiator._ensure_registered()


def self_indexed_dataset_types() -> frozenset[str]:
    """Dataset types whose creator builds and splits its own index (``indexed`` is false).

    They skip ``ManifestLoader``'s pre-split. The data director and the split-leakage
    audit both read this, so the audit replays the split the run actually makes.
    """
    from spectramr.data.builders.dataset_routes import DATASET_REGISTRY

    DatasetInstantiator._ensure_registered()
    return frozenset(name for name, entry in DATASET_REGISTRY.items() if not entry.indexed)
