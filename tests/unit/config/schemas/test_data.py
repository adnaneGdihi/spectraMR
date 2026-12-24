"""Unit tests for DataConfigSchema loader-knob handling (WS4).

Pins the ``max_prefetch`` → ``prefetch_factor`` fold: ``prefetch_factor`` is the
single authoritative knob every live loader path reads, and the deprecated
``max_prefetch`` alias is folded into it non-destructively so pre-existing YAMLs
(8 arms set ``max_prefetch``) keep both their value and their ability to load
under ``extra="forbid"``.
"""

import re
from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.data import (
    CoilsConfigSchema,
    CoilWhiteningConfigSchema,
    DataConfigSchema,
    DataLoaderConfigSchema,
    DataPairingConfigSchema,
    MRIxFieldsDataConfigSchema,
)
from tests.utils.corpus import tracked_yamls


class TestRescaleRangeIsRefused:
    """``data.processing.rescale_range`` is read by nothing (#2739).

    ``minmax`` and ``percentile`` take their output range from
    ``normalization_kwargs.out_range``; 30 arms declared ``rescale_range: [-1, 1]`` with
    ``data_range: 2.0`` and trained on (0, 1), so their PSNR read about 6 dB high.
    """

    def test_the_nested_spelling_raises_and_names_the_knob_that_is_read(self) -> None:
        with pytest.raises(ValidationError, match=r"normalization_kwargs\.out_range"):
            DataConfigSchema(
                processing={"normalization_type": "minmax", "rescale_range": [-1.0, 1.0]}
            )

    def test_the_legacy_top_level_spelling_raises_too(self) -> None:
        with pytest.raises(ValidationError, match=r"`data\.rescale_range` was renamed"):
            DataConfigSchema(rescale_range=[-1.0, 1.0])

    def test_an_arm_that_does_not_declare_it_loads(self) -> None:
        cfg = DataConfigSchema(
            processing={
                "normalization_type": "minmax",
                "normalization_kwargs": {"out_range": [-1.0, 1.0]},
            }
        )
        assert cfg.processing.normalization_kwargs["out_range"] == [-1.0, 1.0]


class TestPrefetchFold:
    """Both retired prefetch spellings are refused, naming ``data.loader.prefetch_factor``."""

    @pytest.mark.parametrize("key", ["max_prefetch", "prefetch_factor"])
    def test_a_retired_spelling_is_refused(self, key):
        with pytest.raises(ValidationError, match=r"data\.loader\.prefetch_factor"):
            DataConfigSchema(**{key: 4})

    def test_the_canonical_spelling_loads(self):
        assert DataConfigSchema(loader={"prefetch_factor": 4}).loader.prefetch_factor == 4

    def test_neither_set_uses_default(self):
        assert DataConfigSchema().loader.prefetch_factor == "auto"

    def test_use_async_dataloader_is_refused_as_removed(self):
        with pytest.raises(ValidationError, match=r"`data\.use_async_dataloader` was removed.*nothing read it"):
            DataConfigSchema(use_async_dataloader=False)


class TestTargetMode:
    """M4Raw NEX averaging knob — phase_aligned_mean fixes complex-mean cancellation."""

    def test_default_is_complex_mean(self):
        assert DataConfigSchema().target_mode == "complex_mean"

    def test_phase_aligned_mean_accepted(self):
        assert (
            DataConfigSchema(target_mode="phase_aligned_mean").target_mode == "phase_aligned_mean"
        )

    def test_unknown_mode_rejected(self):
        with pytest.raises(ValidationError):
            DataConfigSchema(target_mode="bogus")

    def test_nex_target_exclude_input_defaults_false(self):
        # Default off -> byte-identical legacy all-reps target.
        assert DataConfigSchema().nex_target_exclude_input is False

    def test_nex_target_exclude_input_opt_in(self):
        assert DataConfigSchema(nex_target_exclude_input=True).nex_target_exclude_input is True

    # --- use_repetitions: the route decides (2026-09-02, cohort review T0.1) ---

    def test_use_repetitions_defaults_to_none_so_the_route_decides(self):
        """None, not False: the m4raw route averages repetitions by default and
        46 corpus arms never declare the knob. A False default wired as-is would
        have flipped them to single-rep targets."""
        assert DataConfigSchema().use_repetitions is None

    @pytest.mark.parametrize("declared", [True, False])
    def test_use_repetitions_explicit_value_is_kept(self, declared):
        assert DataConfigSchema(use_repetitions=declared).use_repetitions is declared

    # --- nex_fallback: what a <3-rep group does under leave-one-out ---

    def test_nex_fallback_defaults_to_error(self):
        assert DataConfigSchema().nex_fallback == "error"

    def test_nex_fallback_all_reps_requires_leave_one_out(self):
        """The knob is read only under leave-one-out; declaring it with the
        all-reps reference is an unread knob (non-negotiable 8) -> refuse."""
        with pytest.raises(ValidationError, match="nex_fallback is read only"):
            DataConfigSchema(nex_fallback="all_reps")

    def test_nex_fallback_all_reps_accepted_under_leave_one_out(self):
        cfg = DataConfigSchema(nex_target_exclude_input=True, nex_fallback="all_reps")
        assert cfg.nex_fallback == "all_reps"

    def test_nex_registration_defaults_to_none(self):
        assert DataConfigSchema().nex_registration == "none"

    def test_nex_registration_unknown_value_rejected(self):
        with pytest.raises(ValidationError):
            DataConfigSchema(nex_registration="affine")

    def test_nex_fallback_unknown_value_rejected(self):
        with pytest.raises(ValidationError):
            DataConfigSchema(nex_target_exclude_input=True, nex_fallback="warn")

    @pytest.mark.parametrize("value", [0, 2])
    def test_device_prefetch_accepts_non_negative_ints(self, value):
        assert DataConfigSchema(loader={"device_prefetch": value}).loader.device_prefetch == value

    @pytest.mark.parametrize("value", [-1, True, "2", 1.5])
    def test_device_prefetch_refuses_everything_else(self, value):
        with pytest.raises(ValidationError, match="device_prefetch"):
            DataConfigSchema(loader={"device_prefetch": value})

    def test_device_prefetch_defaults_to_two(self):
        assert DataConfigSchema().loader.device_prefetch == 2

    def test_prefetch_factor_of_one_is_accepted(self):
        assert DataConfigSchema(loader={"prefetch_factor": 1}).loader.prefetch_factor == 1


class TestBidirectionalMode:
    """ULF↔HF direction knob; hf_to_hf / ulf_to_ulf are single-field autoencode."""

    def test_default_is_ulf_to_hf(self):
        assert DataConfigSchema().pairing.bidirectional_mode == "ulf_to_hf"

    @pytest.mark.parametrize("mode", ["ulf_to_hf", "hf_to_ulf", "hf_to_hf", "ulf_to_ulf"])
    def test_valid_modes_accepted(self, mode):
        assert DataConfigSchema(
            pairing={"bidirectional_mode": mode}
        ).pairing.bidirectional_mode == mode

    def test_unknown_mode_rejected(self):
        with pytest.raises(ValidationError):
            DataConfigSchema(pairing={"bidirectional_mode": "hf_to_ulf_wrong"})


def test_mrixfields_rescale_per_image_defaults_off() -> None:
    """The MRIxFields corpus is already [0,1]; per-image renorm is opt-in.

    Renormalising source and target each to [0,1] erases the cross-field intensity
    relationship that field translation exists to learn, so the default must stay
    off. Pinned here because flipping it silently changes the reference every
    MRIxFields metric grades against.
    """
    from spectramr.config.schemas.data import DataConfigSchema

    assert MRIxFieldsDataConfigSchema.model_fields["rescale_per_image"].default is False
    cfg = DataConfigSchema(data_dir="/tmp", dataset_type="mrixfields")
    assert cfg.mrixfields.rescale_per_image is False
    assert (
        DataConfigSchema(
            data_dir="/tmp",
            dataset_type="mrixfields",
            mrixfields={"rescale_per_image": True},
        ).mrixfields.rescale_per_image
        is True
    )


class TestKSpaceScaleDomain:
    """``kspace_scale_domain`` selects where the robust scale is measured.

    Added when the double k-space normalization (dataset AND transform) was
    removed: the Parseval/image-domain scale that ``M4RawRepetitionDataset``
    computed inline moved into ``KSpaceNormalizationTransform``, so arms that
    need it must be able to ask for it.
    """

    def test_defaults_to_kspace(self):
        assert DataConfigSchema().processing.kspace_scale_domain == "kspace"

    def test_accepts_every_domain_the_normalizer_implements(self):
        """The schema Literal and ``KSPACE_SCALE_DOMAINS`` must not drift: a
        domain the transform implements but the schema rejects is unreachable."""
        from spectramr.data.normalization.kspace_scale import KSPACE_SCALE_DOMAINS

        assert "acs_window" in KSPACE_SCALE_DOMAINS  # the 2-D masks' calibration window
        for domain in KSPACE_SCALE_DOMAINS:
            processing = {"kspace_scale_domain": domain}
            assert DataConfigSchema(processing=processing).processing.kspace_scale_domain == domain

    def test_rejects_unknown_domain(self):
        """Closed enum — a typo must fail at load time, not degrade silently."""
        with pytest.raises(ValidationError):
            DataConfigSchema(processing={"kspace_scale_domain": "parseval"})


class TestKSpaceScaleReference:
    """``kspace_scale_reference`` picks the subject image the scale is measured on."""

    def test_defaults_to_the_historical_target_order(self):
        assert DataConfigSchema().processing.kspace_scale_reference == "target"

    def test_the_literal_matches_the_transforms_advertised_set(self):
        from spectramr.data.normalization.kspace_scale import KSPACE_SCALE_REFERENCES

        for reference in KSPACE_SCALE_REFERENCES:
            processing = {"kspace_scale_reference": reference}
            parsed = DataConfigSchema(processing=processing).processing
            assert parsed.kspace_scale_reference == reference

    def test_rejects_unknown_reference_at_load(self):
        """PLANTED: a typo fails at load, not as a silent target-first scale."""
        with pytest.raises(ValidationError):
            DataConfigSchema(processing={"kspace_scale_reference": "kspace"})


class TestNormalizationTypeLiteral:
    """The Literal may only advertise strategies the transform builder implements.

    ``'scalar'`` was a member with NO dispatch branch in either
    ``build_train_transforms`` or ``build_val_transforms``: an arm declaring it
    loaded clean, warned once on the train side, appended nothing, and then
    trained AND was graded on un-normalised data. Removed 2026-08-04 (0 arms
    declared it) -- pitfall #15, an advertised knob nothing reads. Re-add it
    here only together with both dispatch branches.
    """

    _SUPPORTED = ("none", "standard", "minmax", "percentile", "robust_percentile")

    def test_scalar_is_rejected_by_the_sub_block(self):
        from spectramr.config.schemas.data import DataProcessingConfigSchema

        with pytest.raises(ValidationError, match="normalization_type"):
            DataProcessingConfigSchema(normalization_type="scalar")

    def test_scalar_is_rejected_through_the_legacy_flat_spelling_too(self):
        """The retired flat spelling is refused whatever its value."""
        with pytest.raises(ValidationError, match="normalization_type"):
            DataConfigSchema(normalization_type="scalar")

    @pytest.mark.parametrize("value", _SUPPORTED)
    def test_supported_values_validate(self, value):
        from spectramr.config.schemas.data import DataProcessingConfigSchema

        assert DataProcessingConfigSchema(normalization_type=value).normalization_type == value
        assert DataConfigSchema(
            processing={"normalization_type": value}
        ).processing.normalization_type == value

    def test_robust_percentile_is_still_accepted(self):
        assert (
            DataConfigSchema(
                processing={"normalization_type": "robust_percentile"}
            ).processing.normalization_type
            == "robust_percentile"
        )

    def test_default_is_none(self):
        assert DataConfigSchema().processing.normalization_type == "none"


class TestNoUndeclaredDataBlockReads:
    """No code may read a ``config.data.<x>`` that ``DataConfigSchema`` does not declare.

    ``DataConfigSchema`` is ``extra="ignore"``, which hides this two ways:

    * a bare ``config.data.foo`` raises ``AttributeError`` **at runtime**, on a
      path no test covers — this is how ``make_dataset`` / ``make_dataloader``
      crashed on their first line for every config, and how ``infer``'s
      preprocessing crashed on its gate;
    * a ``hasattr(config.data, "foo")`` guard is permanently ``False``, so the
      branch behind it is dead and the mechanism it gates never fires
      (pitfall #9 / #16) — this is how ``multislice_enabled`` was advertised in
      two docstrings while being unreachable.

    AST-based, not a grep: source text cannot distinguish a real attribute read
    from the same words in a docstring or a log message, and it would flag
    method calls such as ``config.data.resolve_mode(...)``.

    Verified to fail on the pre-fix tree with 6 names across 14 sites.
    """

    _CONFIG_CHAINS = ("config.data", "settings.data")

    @staticmethod
    def _dotted(node) -> str | None:
        """Flatten ``a.b.c`` to ``"a.b.c"``; ``None`` if the base is not a Name."""
        import ast

        parts: list[str] = []
        cur = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if not isinstance(cur, ast.Name):
            return None
        parts.append(cur.id)
        return ".".join(reversed(parts))

    @classmethod
    def _aliases_in(cls, scope) -> set[str]:
        """Locals bound to the data block by assignments directly in ``scope``.

        Two forms, both real in-tree: ``x = config.data`` and
        ``x = getattr(config, "data", None)`` (the latter is what
        ``pipelines/train.py`` used, which hid its dead ``image_size`` branch).

        The source must be a *config* chain, not merely ``.data``: torch tensors
        and TorchIO subjects both carry ``.data``, so a bare ``attr == "data"``
        rule collects every ``x = subject[k].data`` and then reports ``.dtype``
        and ``.clone`` as undeclared config fields.
        """
        import ast

        out: set[str] = set()
        for node in ast.walk(scope):
            if not isinstance(node, ast.Assign):
                continue
            v = node.value
            ok = False
            if isinstance(v, ast.Attribute) and v.attr == "data":
                chain = cls._dotted(v)
                ok = chain is not None and chain.endswith(cls._CONFIG_CHAINS)
            elif (
                isinstance(v, ast.Call)
                and isinstance(v.func, ast.Name)
                and v.func.id == "getattr"
                and len(v.args) >= 2
                and isinstance(v.args[1], ast.Constant)
                and v.args[1].value == "data"
            ):
                base = v.args[0]
                name = (
                    base.id
                    if isinstance(base, ast.Name)
                    else (cls._dotted(base) or "").rpartition(".")[2]
                )
                ok = name in {"config", "settings"}
            if ok:
                out.update(t.id for t in node.targets if isinstance(t, ast.Name))
        return out

    def test_no_undeclared_config_data_attribute_reads(self) -> None:
        import ast
        import pathlib

        from spectramr.config.schemas.data import DataConfigSchema

        # Methods / properties / validators are legitimate non-field attributes.
        allowed = set(DataConfigSchema.model_fields) | {
            n for n in dir(DataConfigSchema) if not n.startswith("__")
        }

        offenders: dict[str, list[str]] = {}
        for path in sorted(pathlib.Path("src/spectramr").rglob("*.py")):
            try:
                tree = ast.parse(path.read_text(errors="ignore"))
            except SyntaxError:  # pragma: no cover - not expected in-tree
                continue
            # Aliases resolve per *function*, not per module: spec_card.py binds
            # `data = getattr(config, "data", None)` in one function and uses an
            # unrelated dict also named `data` in another, so a module-wide set
            # would report that dict's `.get` as a config field.
            # Pass 1 walks the module with NO aliases (pure `config.data.x`
            # chains); pass 2 walks each function with only that function's own
            # aliases. A single module-wide alias set would let a binding in one
            # function leak into another — `spec_card._derive_data_form` binds
            # `data = getattr(config, "data", None)` while `_format_card` takes
            # an unrelated `data: dict`, whose `.get` would then read as a field.
            scopes: list = [(tree, set())] + [
                (n, self._aliases_in(n))
                for n in ast.walk(tree)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            for scope, aliases in scopes:
                if not aliases and scope is not tree:
                    continue
                for node in ast.walk(scope):
                    if not isinstance(node, ast.Attribute):
                        continue
                    dotted = self._dotted(node)
                    if dotted is None:
                        continue
                    head, _, leaf = dotted.rpartition(".")
                    if not (head.endswith(self._CONFIG_CHAINS) or head in aliases):
                        continue
                    if leaf in allowed:
                        continue
                    offenders.setdefault(leaf, []).append(f"{path}:{node.lineno}")

        assert not offenders, (
            "these names are read off `config.data` but DataConfigSchema does "
            "not declare them. Because the block is extra='ignore' a bare read "
            "raises AttributeError at runtime and a hasattr guard is silently "
            "False forever. Declare the field, or read the canonical one:\n  "
            + "\n  ".join(f"{k}: {sorted(set(v))}" for k, v in sorted(offenders.items()))
        )

    def test_multislice_enabled_is_declared_and_defaults_off(self) -> None:
        """Regression: two strategies documented this flag as 'an explicit config
        flag to avoid ambiguous shape heuristics' while it was undeclared, so the
        multi-slice branch could never run."""
        from spectramr.config.schemas.data import DataConfigSchema

        assert "multislice_enabled" in DataConfigSchema.model_fields
        assert DataConfigSchema().multislice_enabled is False


class TestTransformSpecSchema:
    """``data.processing.transforms`` entries are typed (finding D9).

    The field was ``list[dict[str, Any]]`` -- anything validated, and the only
    consumer matched one literal name and dropped the rest in silence.
    """

    def test_name_is_required(self):
        """One committed arm spells the key ``type:``; it must not validate."""
        from pydantic import ValidationError

        from spectramr.config.schemas.data import TransformSpecSchema

        with pytest.raises(ValidationError):
            TransformSpecSchema(type="scout_acquisition")

    def test_nested_kwargs_are_returned(self):
        from spectramr.config.schemas.data import TransformSpecSchema

        spec = TransformSpecSchema(name="phase_residual", kwargs={"kernel_size": 9})
        assert spec.resolved_kwargs() == {"kernel_size": 9}

    def test_flat_kwargs_are_accepted(self):
        """Back-compat: the committed graph_encoding arms write kwargs flat."""
        from spectramr.config.schemas.data import TransformSpecSchema

        spec = TransformSpecSchema(name="graph_encoding", k_neighbors=8, max_nodes=64)
        assert spec.resolved_kwargs() == {"k_neighbors": 8, "max_nodes": 64}

    def test_nested_kwargs_win_over_a_flat_collision(self):
        from spectramr.config.schemas.data import TransformSpecSchema

        spec = TransformSpecSchema(name="phase_residual", kernel_size=3, kwargs={"kernel_size": 11})
        assert spec.resolved_kwargs() == {"kernel_size": 11}

    def test_processing_block_accepts_a_list_of_specs(self):
        from spectramr.config.schemas.data import DataProcessingConfigSchema

        cfg = DataProcessingConfigSchema(
            transforms=[{"name": "phase_residual", "kwargs": {"kernel_size": 5}}]
        )
        assert cfg.transforms[0].name == "phase_residual"
        assert cfg.transforms[0].resolved_kwargs() == {"kernel_size": 5}


class TestDatasetTypeVocabulary:
    """``CANONICAL_DATASET_TYPES`` / ``DATASET_TYPE_ALIASES`` are the SSOT."""

    def test_aliases_all_resolve_to_a_canonical_type(self):
        from spectramr.config.schemas.data import (
            CANONICAL_DATASET_TYPES,
            DATASET_TYPE_ALIASES,
        )

        for alias, target in DATASET_TYPE_ALIASES.items():
            assert target in CANONICAL_DATASET_TYPES, f"{alias} -> {target} not canonical"

    def test_no_alias_shadows_a_canonical_name(self):
        """An alias that is also canonical would fold a valid type away."""
        from spectramr.config.schemas.data import (
            CANONICAL_DATASET_TYPES,
            DATASET_TYPE_ALIASES,
        )

        assert not (set(DATASET_TYPE_ALIASES) & set(CANONICAL_DATASET_TYPES))

    def test_schema_docstring_points_to_the_alias_table_instead_of_restating_it(self):
        """The alias table has one owner; the docstring points to it."""
        doc = DataConfigSchema.__doc__ or ""
        assert "DATASET_TYPE_ALIASES" in doc
        assert "→" not in doc

    def test_graph_mri_is_no_longer_accepted(self):
        """Canonical with no dataset class; 0 arms declared it."""
        from pydantic import ValidationError

        from spectramr.config.schemas.data import DataConfigSchema

        with pytest.raises(ValidationError):
            DataConfigSchema(dataset_type="graph_mri")

    @pytest.mark.parametrize(
        "alias,expected",
        [
            ("fastmri_brain", "kspace"),
            ("2d", "image"),
            ("3d", "nifti"),
            ("paired_mri", "nifti_paired"),
            ("slice_paired", "npy_slice"),
        ],
    )
    def test_aliases_still_fold(self, alias, expected):
        from spectramr.config.schemas.data import DataConfigSchema

        assert DataConfigSchema(dataset_type=alias).dataset_type == expected

    def test_unknown_type_error_names_both_tables(self):
        from pydantic import ValidationError

        from spectramr.config.schemas.data import DataConfigSchema

        with pytest.raises(ValidationError) as exc:
            DataConfigSchema(dataset_type="nonsense")
        msg = str(exc.value)
        assert "Canonical types" in msg and "aliases" in msg


class TestTemporalTargetPairingIsDeclared:
    """``temporal.target_source`` must be said, never inferred.

    ``target_suffix is None`` could mean "self-paired" or "the author forgot".
    Reading it as the former on an arm with no degradation transform trains the
    identity and reports excellent PSNR (pitfall #16), so silence raises.
    """

    def test_enabled_without_target_source_raises(self):
        from pydantic import ValidationError

        from spectramr.config.schemas.data import TemporalConfigSchema

        with pytest.raises(ValidationError) as exc:
            TemporalConfigSchema(enabled=True)
        msg = str(exc.value)
        assert "target_source" in msg
        # The message has to name both ways out, not just the rule.
        assert "'sibling'" in msg and "'self'" in msg

    def test_disabled_block_is_untouched(self):
        """Every non-cine arm carries this block by default_factory.

        A required field here would have broken all of them; the guard is
        gated on ``enabled`` for that reason.
        """
        from spectramr.config.schemas.data import TemporalConfigSchema

        assert TemporalConfigSchema().target_source is None

    def test_sibling_without_suffix_raises(self):
        from pydantic import ValidationError

        from spectramr.config.schemas.data import TemporalConfigSchema

        with pytest.raises(ValidationError, match="target_suffix"):
            TemporalConfigSchema(enabled=True, target_source="sibling")

    def test_self_with_suffix_raises_as_incoherent(self):
        """A suffix that is never read is a config the author misunderstood."""
        from pydantic import ValidationError

        from spectramr.config.schemas.data import TemporalConfigSchema

        with pytest.raises(ValidationError, match="no sibling is ever read"):
            TemporalConfigSchema(enabled=True, target_source="self", target_suffix="_gt.nii.gz")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"target_source": "self"},
            {"target_source": "sibling", "target_suffix": "_gt.nii.gz"},
        ],
    )
    def test_coherent_declarations_construct(self, kwargs):
        from spectramr.config.schemas.data import TemporalConfigSchema

        cfg = TemporalConfigSchema(enabled=True, **kwargs)
        assert cfg.target_source == kwargs["target_source"]

    def test_glob_pattern_is_a_knob_not_a_hardcode(self):
        """It was hardcoded in ``build_cine_index``'s only caller.

        That made every non-ACDC layout -- and the ``.npy`` / ``.pt`` formats
        ``_load_4d_volume`` supports -- unreachable.
        """
        from spectramr.config.schemas.data import TemporalConfigSchema

        assert TemporalConfigSchema().glob_pattern == "**/*4d.nii.gz"
        cfg = TemporalConfigSchema(enabled=True, target_source="self", glob_pattern="**/*.npy")
        assert cfg.glob_pattern == "**/*.npy"


class TestQuantitativeInputSourceIsDeclared:
    """``quantitative.input_source`` must be stated, never inferred (2026-08-05).

    ``input_paths`` being the target maps is a legitimate mode (generative
    modelling of the map distribution — what ``build_nist_mrf_manifest.py``
    writes) and also the identity trap for any arm that means to *predict* the
    maps. The two are indistinguishable from the config alone, so the arm
    declares which it is and ``QuantitativeMapDataset`` checks the claim.
    """

    def test_enabled_without_input_source_raises(self):
        from spectramr.config.schemas.data import QuantitativeConfigSchema

        with pytest.raises(ValidationError, match="requires an explicit"):
            QuantitativeConfigSchema(enabled=True, target_maps=["t1", "t2"])

    @pytest.mark.parametrize("source", ["contrasts", "maps"])
    def test_declared_input_source_is_accepted(self, source):
        from spectramr.config.schemas.data import QuantitativeConfigSchema

        cfg = QuantitativeConfigSchema(enabled=True, target_maps=["t1", "t2"], input_source=source)
        assert cfg.input_source == source

    def test_disabled_block_needs_no_declaration(self):
        """The default (disabled) block must stay constructible — 1000+ arms
        never mention `quantitative:` at all."""
        from spectramr.config.schemas.data import QuantitativeConfigSchema

        assert QuantitativeConfigSchema().input_source is None

    def test_unknown_input_source_is_rejected(self):
        from spectramr.config.schemas.data import QuantitativeConfigSchema

        with pytest.raises(ValidationError):
            QuantitativeConfigSchema(enabled=True, target_maps=["t1"], input_source="whatever")


class TestLegacySizeKeysAreRefused:
    """`img_size`/`target_size`/`image_size` under `data` are refused, alone or beside a patch size."""

    LEGACY = ("img_size", "target_size", "image_size")
    MESSAGE = r"`data\.{key}` was retired.*`data\.sampling\.patch_size: \[H, W, D\]`"

    @pytest.mark.parametrize("key", LEGACY)
    @pytest.mark.parametrize("value", [256, [128, 128], [128, 128, 1]])
    def test_beside_a_declared_patch_size(self, key, value):
        with pytest.raises(ValidationError, match=self.MESSAGE.format(key=key)):
            DataConfigSchema(**{key: value}, sampling={"patch_size": [256, 256, 1]})

    @pytest.mark.parametrize("key", LEGACY)
    @pytest.mark.parametrize("value", [192, [128, 128]])
    def test_alone(self, key, value):
        with pytest.raises(ValidationError, match=self.MESSAGE.format(key=key)):
            DataConfigSchema(**{key: value})

    @pytest.mark.parametrize("key", LEGACY)
    def test_beside_the_flat_patch_size(self, key):
        with pytest.raises(ValidationError, match=self.MESSAGE.format(key=key)):
            DataConfigSchema(**{key: 256}, patch_size=[256, 256, 1])

    def test_a_flat_patch_size_is_refused_even_beside_the_canonical_one(self):
        with pytest.raises(ValidationError, match=r"data\.sampling\.patch_size"):
            DataConfigSchema(patch_size=[64, 64, 1], sampling={"patch_size": [32, 32, 1]})

    def test_the_canonical_patch_size_alone_loads(self):
        cfg = DataConfigSchema(sampling={"patch_size": [128, 128, 1]})
        assert tuple(cfg.sampling.patch_size) == (128, 128, 1)


class TestDataOutputDomainIsDrained:
    """``data.output_domain`` is promoted to ``raise`` (Wave 3.3, #919).

    The leaf ``output_domain`` has **three unrelated owners**, which is what
    makes this the record where a leaf-name measurement does real damage:

    - ``data.output_domain`` -- this record, 0 corpus declarations.
    - ``losses.output_domain`` -- a separate record, since drained to ``raise``
      as well.
    - the ``@register_model`` ``output_domain`` capability -- 51 files under
      ``models/generators/``.

    A grep for the leaf returns 2926 hits corpus-wide and every one of them
    belongs to one of the other two. Promoting on that number would have
    promoted the wrong record and broken 101 arms at load.
    """

    def test_the_drained_flat_spelling_now_raises(self) -> None:
        with pytest.raises(ValidationError, match="output_domain"):
            DataConfigSchema(output_domain="image")

    def test_the_error_names_the_canonical_replacement(self) -> None:
        """A rename that raises without naming its destination is a dead end."""
        with pytest.raises(ValidationError) as exc:
            DataConfigSchema(output_domain="image")
        assert "data.domain.output" in str(exc.value)

    def test_the_canonical_path_still_works(self) -> None:
        """Anti-vacuity: a schema that rejected the block outright would satisfy
        the raise-test above while breaking every arm that migrated."""
        assert DataConfigSchema(domain={"output": "kspace"}).domain.output == "kspace"

    def test_the_losses_sibling_is_refused_too(self) -> None:
        """Same leaf, separate records: each names its own canonical path."""
        from spectramr.config.schemas.renames import RENAMES

        assert RENAMES["data.output_domain"].posture == "raise"
        assert RENAMES["losses.output_domain"].posture == "raise"
        assert RENAMES["losses.output_domain"].canonical == "losses.policy.output_domain"


# ---------------------------------------------------------------------------
# num_workers is a memory multiplier, and said so nowhere
# ---------------------------------------------------------------------------
class TestNumWorkersDocumentsItsMemoryCost:
    """``num_workers`` shipped as a bare ``Field(default=4, ge=0)`` -- no
    description at all -- while its own sibling in this same module,
    ``MRIxFieldsDataConfigSchema.max_resident_volumes``, documented the very
    multiplication it participates in (``~226 MB per volume ... times
    num_workers``).

    So the downstream knob explained the multiplier and the knob that *does* the
    multiplying was silent.
    """

    def test_the_knob_is_documented(self) -> None:
        """The defect itself: a knob that multiplies memory must say so
        (non-negotiable 8 -- an exposed knob is read, validated *and* legible)."""
        desc = DataLoaderConfigSchema.model_fields["num_workers"].description
        assert desc, "num_workers multiplies per-worker memory and must document it"

    def test_it_names_what_memory_and_cores_scale_with(self) -> None:
        """Workers are threads: memory follows the decoded window, cores the measured profile."""
        desc = DataLoaderConfigSchema.model_fields["num_workers"].description or ""
        assert "prefetch_factor" in desc and "cpu_profile" in desc

    def test_the_assertion_is_not_vacuous(self) -> None:
        """Anti-vacuity: ``.description`` must actually be able to come back empty,
        or the two assertions above pass for reasons unrelated to this field.

        ``batch_size`` sits directly above ``num_workers`` in the same schema and
        is still bare, so it stands as the live control. If it ever gains a
        description this assertion should be repointed, not deleted -- the point
        is that *some* field proves the accessor reports absence.
        """
        assert DataLoaderConfigSchema.model_fields["batch_size"].description is None


class TestHeldOutTestIndex:
    """``data.source.test_index_path`` (cohort review 2026-09-02, T0.3)."""

    def test_defaults_to_none(self):
        from spectramr.config.schemas.data import DataSourceConfigSchema

        assert DataSourceConfigSchema().test_index_path is None

    @pytest.mark.parametrize("twin", ["index_path", "validation_index_path"])
    def test_test_index_equal_to_train_or_val_is_rejected(self, twin):
        """The planted violation: a 'held-out' set that is the training set."""
        from spectramr.config.schemas.data import DataSourceConfigSchema

        with pytest.raises(ValidationError, match="cannot be the set"):
            DataSourceConfigSchema(**{twin: "same.json", "test_index_path": "same.json"})

    def test_distinct_test_index_is_kept(self):
        from spectramr.config.schemas.data import DataSourceConfigSchema

        src = DataSourceConfigSchema(
            index_path="train.json", validation_index_path="val.json", test_index_path="test.json"
        )
        assert src.test_index_path == "test.json"


class TestCalibrationIndex:
    """``data.source.calibration_index_path`` (Stage A residual calibration, A3)."""

    def test_defaults_to_none(self):
        from spectramr.config.schemas.data import DataSourceConfigSchema

        assert DataSourceConfigSchema().calibration_index_path is None

    @pytest.mark.parametrize("twin", ["index_path", "validation_index_path", "test_index_path"])
    def test_calibration_index_equal_to_a_scored_manifest_is_rejected(self, twin):
        from spectramr.config.schemas.data import DataSourceConfigSchema

        with pytest.raises(ValidationError, match=f"calibration_index_path equals data.source.{twin}"):
            DataSourceConfigSchema(**{twin: "same.json", "calibration_index_path": "same.json"})

    def test_distinct_calibration_index_is_kept(self):
        from spectramr.config.schemas.data import DataSourceConfigSchema

        src = DataSourceConfigSchema(
            index_path="train.json",
            validation_index_path="val.json",
            test_index_path="test.json",
            calibration_index_path="cal.json",
        )
        assert src.calibration_index_path == "cal.json"


class TestRepPairTargetMode:
    """``target_mode: rep_pair`` is the leave-one-out pair by definition."""

    def test_rep_pair_requires_the_input_to_be_excluded(self) -> None:
        from spectramr.config.schemas.data import DataConfigSchema

        with pytest.raises(ValueError, match="rep_pair"):
            DataConfigSchema(target_mode="rep_pair")

    def test_rep_pair_with_exclusion_loads(self) -> None:
        from spectramr.config.schemas.data import DataConfigSchema

        cfg = DataConfigSchema(target_mode="rep_pair", nex_target_exclude_input=True)
        assert cfg.target_mode == "rep_pair"

    def test_val_rep_pair_requires_the_input_to_be_excluded(self) -> None:
        """The exclusion knob is shared by both splits; the val dataset raises without it."""
        from spectramr.config.schemas.data import DataConfigSchema

        with pytest.raises(ValueError, match="val_target_mode='rep_pair'"):
            DataConfigSchema(target_mode="phase_aligned_mean", val_target_mode="rep_pair")
        with pytest.raises(ValueError, match="val_target_mode='rep_pair'"):
            DataConfigSchema(
                target_mode="phase_aligned_mean",
                val_target_mode="rep_pair",
                nex_target_exclude_input=False,
            )

    def test_val_rep_pair_with_exclusion_loads(self) -> None:
        from spectramr.config.schemas.data import DataConfigSchema

        cfg = DataConfigSchema(
            target_mode="phase_aligned_mean",
            val_target_mode="rep_pair",
            nex_target_exclude_input=True,
        )
        assert cfg.val_target_mode == "rep_pair"


class TestSliceLevelRecords:
    """``data.slice_level_records`` (#1757) is declared, off by default, and
    read only by the m4raw route. ``DataConfigSchema`` is ``extra="ignore"``,
    so an undeclared spelling would be swallowed silently: the field's
    presence is itself the contract."""

    def test_is_a_declared_field_that_defaults_off(self) -> None:
        from spectramr.config.schemas.data import DataConfigSchema

        assert "slice_level_records" in DataConfigSchema.model_fields
        assert DataConfigSchema().slice_level_records is False

    def test_on_an_m4raw_arm_it_loads(self) -> None:
        from spectramr.config.schemas.data import DataConfigSchema

        cfg = DataConfigSchema(dataset_type="m4raw", slice_level_records=True)
        assert cfg.slice_level_records is True

    def test_on_any_other_route_it_is_refused(self) -> None:
        """Planted violation: the knob would be unread (non-negotiable 8)."""
        from spectramr.config.schemas.data import DataConfigSchema

        with pytest.raises(ValueError, match="read only by dataset_type 'm4raw'"):
            DataConfigSchema(dataset_type="kspace", slice_level_records=True)

    def test_an_alias_of_m4raw_is_canonicalised_before_the_gate(self) -> None:
        """``mode="after"``: the alias has become ``m4raw`` by the time the
        route gate compares, so the spelling does not decide the verdict."""
        from spectramr.config.schemas.data import DATASET_TYPE_ALIASES, DataConfigSchema

        alias = next(k for k, v in DATASET_TYPE_ALIASES.items() if v == "m4raw")
        cfg = DataConfigSchema(dataset_type=alias, slice_level_records=True)
        assert cfg.dataset_type == "m4raw" and cfg.slice_level_records is True

    def test_off_on_any_route_is_fine(self) -> None:
        from spectramr.config.schemas.data import DataConfigSchema

        assert (
            DataConfigSchema(dataset_type="kspace", slice_level_records=False).slice_level_records
            is False
        )


_ORDERED = {"dataset_type": "m4raw", "n2n_pairing": "ordered", "pairing": {"single_contrast": True}}
_R2R = {**_ORDERED, "target_mode": "r2r", "val_target_mode": "phase_aligned_mean"}

class TestR2RTargetMode:
    """``target_mode: 'r2r'`` and the two nonlinearities that silently break it.

    R2R's guarantee is second-moment: ``Cov(y + a z, y - z/a) = 0``, which makes
    the L1/L2 minimiser the CLEAN image even though no clean image is ever shown.
    That identity survives LINEAR maps (``Cov(A a, A b) = A Cov(a, b) A^H``) and
    dies under a nonlinearity -- SILENTLY, because the loss still falls. So both
    nonlinear stages in this pipeline raise here rather than degrade (NN#3).
    """

    def test_r2r_is_in_the_target_mode_vocabulary(self):
        assert DataConfigSchema(**_R2R).target_mode == "r2r"

    def test_r2r_alpha_defaults_to_one(self):
        """alpha=1 splits the noise evenly: 2*Sigma into each half."""
        assert DataConfigSchema(**_R2R).r2r_alpha == 1.0

    def test_r2r_alpha_is_accepted_under_r2r(self):
        assert DataConfigSchema(**_R2R, r2r_alpha=0.5).r2r_alpha == 0.5

    @pytest.mark.parametrize("bad_alpha", [0.0, -1.0])
    def test_non_positive_alpha_is_refused(self, bad_alpha):
        """alpha appears as ``1/alpha`` in the target, so 0 is not a limit."""
        with pytest.raises(ValidationError):
            DataConfigSchema(**_R2R, r2r_alpha=bad_alpha)

    @pytest.mark.parametrize("other_mode", ["complex_mean", "phase_aligned_mean", "rep_pair"])
    def test_alpha_declared_under_another_mode_is_refused(self, other_mode):
        """An unread knob is a defect, not a harmless extra (NN#8)."""
        with pytest.raises(ValidationError, match="r2r_alpha"):
            DataConfigSchema(target_mode=other_mode, r2r_alpha=2.0)

    def test_alpha_declared_with_no_mode_at_all_is_refused(self):
        with pytest.raises(ValidationError, match="r2r_alpha"):
            DataConfigSchema(r2r_alpha=2.0)

    def test_r2r_without_a_validation_reference_is_refused(self):
        """An r2r validation target is a fresh random image every epoch.

        PSNR against it measures the noise draw, and ``track_best_metric`` would
        checkpoint whichever epoch drew kindest. The knob is not optional under
        r2r, so the schema names it rather than defaulting (NN#3).
        """
        with pytest.raises(ValidationError, match="val_target_mode"):
            DataConfigSchema(target_mode="r2r")

    def test_r2r_with_leave_one_out_is_accepted(self):
        """Pins a DELETED guard: this combination used to raise, and must not.

        ``nex_target_exclude_input`` is ONE knob shared by both splits. Under
        r2r the training split never averages -- but the VALIDATION split runs
        ``val_target_mode`` (a real averaging mode), and leave-one-out there is
        what keeps the input repetition out of its own reference. Refusing the
        pair made the whole cohort's arm A unconstructible.
        """
        cfg = DataConfigSchema(**_R2R, nex_target_exclude_input=True)
        assert cfg.nex_target_exclude_input is True
        assert cfg.val_target_mode == "phase_aligned_mean"

    def test_val_target_mode_defaults_to_none(self):
        """None means "serve the training mode to both splits"."""
        assert DataConfigSchema().val_target_mode is None

    def test_val_target_mode_cannot_be_r2r(self):
        """Excluded at the TYPE level: a redrawn target is not a metric reference."""
        with pytest.raises(ValidationError):
            DataConfigSchema(target_mode="r2r", val_target_mode="r2r")

    @pytest.mark.parametrize("train_mode", ["complex_mean", "phase_aligned_mean", "rep_pair"])
    def test_val_target_mode_is_readable_under_every_training_mode(self, train_mode):
        """It is not an r2r-only knob.

        Holding ONE val reference fixed across a cohort is what makes the arms
        comparable, so every arm declares it -- not just the r2r one.
        """
        extra = {"nex_target_exclude_input": True} if train_mode == "rep_pair" else {}
        cfg = DataConfigSchema(
            target_mode=train_mode, val_target_mode="phase_aligned_mean", **extra
        )
        assert cfg.val_target_mode == "phase_aligned_mean"
        assert cfg.target_mode == train_mode

    @pytest.mark.parametrize("mode", ["rss", "magnitude", "svd"])
    def test_nonlinear_coil_combine_is_refused_under_r2r(self, mode):
        """``|.|`` maps the Gaussian residual to Rician: E[target] != x.

        This is the guard that matters most in practice -- ``dataset_type: m4raw``
        injects ``coils.processing_mode: svd`` through a preset, so an r2r arm
        that does not say ``none`` explicitly gets a nonlinear combine it never
        asked for.
        """
        with pytest.raises(ValidationError, match="processing_mode"):
            DataConfigSchema(**_R2R, coils={"processing_mode": mode})

    def test_linear_coil_path_is_accepted_under_r2r(self):
        cfg = DataConfigSchema(**_R2R, coils={"processing_mode": "none"})
        assert cfg.coils.processing_mode == "none"

    def test_log_scaling_is_refused_under_r2r(self):
        """``log1p`` on magnitude breaks decorrelation the same way a modulus does."""
        with pytest.raises(ValidationError, match="enable_log_scaling"):
            DataConfigSchema(
                **_R2R, coils={"processing_mode": "none"}, processing={"enable_log_scaling": True}
            )

    @pytest.mark.parametrize("mode", ["complex_mean", "phase_aligned_mean", "rep_pair"])
    def test_the_linearity_guards_do_not_fire_for_other_modes(self, mode):
        """The guards are r2r-scoped: every other arm keeps its nonlinear stages.

        Without this, the change would be a corpus-wide break dressed as a new
        feature -- most M4Raw arms DO use a magnitude coil combine.
        """
        extra = {"nex_target_exclude_input": True} if mode == "rep_pair" else {}
        cfg = DataConfigSchema(
            target_mode=mode,
            coils={"processing_mode": "rss"},
            processing={"enable_log_scaling": True},
            **extra,
        )
        assert cfg.target_mode == mode


_NULLSPACE = {
    "target_mode": "nullspace_r2r",
    **_ORDERED,
    "val_target_mode": "phase_aligned_mean",
    "coils": {"processing_mode": "none"},
}


class TestNullspaceR2RTargetMode:
    """``nullspace_r2r``: the coil-split R2R and its two scoped knobs."""

    def test_it_is_in_the_vocabulary_with_the_symmetric_defaults(self):
        cfg = DataConfigSchema(**_NULLSPACE)
        assert cfg.target_mode == "nullspace_r2r"
        assert cfg.r2r_split_angle_deg == 45.0
        assert cfg.r2r_whitening == "committed"

    @pytest.mark.parametrize("whitening", ["none", "committed", "self_calibrated"])
    def test_every_whitener_is_accepted(self, whitening):
        assert DataConfigSchema(**_NULLSPACE, r2r_whitening=whitening).r2r_whitening == whitening

    def test_an_unknown_whitener_raises(self):
        with pytest.raises(ValidationError, match="r2r_whitening"):
            DataConfigSchema(**_NULLSPACE, r2r_whitening="diagonal")

    @pytest.mark.parametrize("angle", [0.0, 90.0, -10.0, 135.0])
    def test_an_angle_outside_the_open_quarter_turn_raises(self, angle):
        with pytest.raises(ValidationError, match="r2r_split_angle_deg"):
            DataConfigSchema(**_NULLSPACE, r2r_split_angle_deg=angle)

    @pytest.mark.parametrize("knob", [("r2r_split_angle_deg", 30.0), ("r2r_whitening", "none")])
    @pytest.mark.parametrize("mode", ["r2r", "phase_aligned_mean", "complex_mean"])
    def test_its_knobs_are_refused_under_any_other_mode(self, knob, mode):
        """Unread knobs are defects (NN#8), even at their default values."""
        name, value = knob
        extra = {"val_target_mode": "phase_aligned_mean"} if mode == "r2r" else {}
        with pytest.raises(ValidationError, match=name):
            DataConfigSchema(target_mode=mode, **{name: value}, **extra)

    def test_r2r_alpha_and_covariance_source_are_refused_under_it(self):
        """The split draws no z; its Sigma is chosen by r2r_whitening instead."""
        with pytest.raises(ValidationError, match="r2r_alpha"):
            DataConfigSchema(**_NULLSPACE, r2r_alpha=1.0)
        with pytest.raises(ValidationError, match="r2r_covariance_source"):
            DataConfigSchema(**_NULLSPACE, r2r_covariance_source="self_calibrated")

    def test_it_needs_a_fixed_validation_reference(self):
        with pytest.raises(ValidationError, match="val_target_mode"):
            DataConfigSchema(target_mode="nullspace_r2r", coils={"processing_mode": "none"})

    @pytest.mark.parametrize("mode", ["rss", "svd"])
    def test_a_coil_combine_is_refused(self, mode):
        with pytest.raises(ValidationError, match="processing_mode"):
            DataConfigSchema(**{**_NULLSPACE, "coils": {"processing_mode": mode}})

    def test_log_scaling_is_refused(self):
        with pytest.raises(ValidationError, match="enable_log_scaling"):
            DataConfigSchema(**_NULLSPACE, processing={"enable_log_scaling": True})


class TestEmitAlternateInput:
    """Read only where an m4raw split averages repetitions (NN#8)."""

    def test_accepted_where_the_validation_split_averages(self):
        cfg = DataConfigSchema(**_NULLSPACE, emit_alternate_input=True)
        assert cfg.emit_alternate_input is True

    @pytest.mark.parametrize(
        ("kwargs", "reason"),
        [
            ({"dataset_type": "kspace"}, "never builds it"),
            (
                {"dataset_type": "m4raw", "use_repetitions": False},
                "loads only the first repetition",
            ),
            (
                {
                    "dataset_type": "m4raw",
                    "target_mode": "rep_pair",
                    "nex_target_exclude_input": True,
                },
                "neither split averages",
            ),
        ],
    )
    def test_refused_wherever_it_would_be_unread(self, kwargs, reason):
        with pytest.raises(ValidationError, match=reason):
            DataConfigSchema(**kwargs, emit_alternate_input=True)

    def test_off_by_default(self):
        assert DataConfigSchema().emit_alternate_input is False


class TestEmitHeldoutRepetitions:
    """Read by the m4raw validation split wherever it does not split the input (NN#8)."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"target_mode": "rep_pair", "nex_target_exclude_input": True},
            {**_NULLSPACE},
        ],
    )
    def test_accepted_on_a_repetition_validation_split(self, kwargs):
        cfg = DataConfigSchema(**{"dataset_type": "m4raw", **kwargs}, emit_heldout_repetitions=True)
        assert cfg.emit_heldout_repetitions is True

    @pytest.mark.parametrize(
        ("kwargs", "reason"),
        [
            ({"dataset_type": "kspace"}, "never builds it"),
            (
                {"dataset_type": "m4raw", "use_repetitions": False},
                "loads only the first repetition",
            ),
        ],
    )
    def test_refused_wherever_it_would_be_unread(self, kwargs, reason):
        with pytest.raises(ValidationError, match=reason):
            DataConfigSchema(**kwargs, emit_heldout_repetitions=True)

    @pytest.mark.parametrize("mode", ["rss_image", "rss_per_channel", "svd", "rss", "magnitude"])
    def test_refused_with_a_coil_combine_the_heldout_keys_would_miss(self, mode):
        with pytest.raises(ValidationError, match="processing_mode"):
            DataConfigSchema(
                dataset_type="m4raw",
                target_mode="rep_pair",
                nex_target_exclude_input=True,
                coils={"processing_mode": mode},
                emit_heldout_repetitions=True,
            )

    def test_off_by_default(self):
        assert DataConfigSchema().emit_heldout_repetitions is False


_MAPS = {"dataset_type": "m4raw", **_NULLSPACE, "pairing": {"single_contrast": True}}


class TestCoilMapsReferenceRootIsRetired:
    """The all-repetitions scoring store was removed (its maps contain the reference, #2510)."""

    def test_the_retired_key_raises_at_load(self):
        with pytest.raises(ValidationError, match="coil_maps_reference_root"):
            DataConfigSchema(**_MAPS, coil_maps_reference_root="databases/m4raw/coil_maps")


class TestCoilMapsRoot:
    """``coil_maps_root``/``coil_maps_missing``: read by the m4raw single-contrast loader only."""

    def test_accepted_on_the_route_that_reads_it(self):
        cfg = DataConfigSchema(
            **_MAPS, coil_maps_root="databases/m4raw/coil_maps", coil_maps_missing="estimate"
        )
        assert cfg.coil_maps_root == "databases/m4raw/coil_maps"
        assert cfg.coil_maps_missing == "estimate"

    def test_off_by_default_and_raise_on_a_miss(self):
        cfg = DataConfigSchema()
        assert cfg.coil_maps_root is None and cfg.coil_maps_missing == "raise"

    def test_the_missing_policy_without_a_root_is_unread(self):
        with pytest.raises(ValidationError, match="coil_maps_missing is read only"):
            DataConfigSchema(**_MAPS, coil_maps_missing="estimate")

    def test_the_recipe_and_acs_width_are_accepted_with_a_root(self):
        cfg = DataConfigSchema(
            **_MAPS, coil_maps_root="x", coil_maps_recipe="input_repetition", coil_maps_acs_size=20
        )
        assert cfg.coil_maps_recipe == "input_repetition" and cfg.coil_maps_acs_size == 20
        default = DataConfigSchema()
        assert default.coil_maps_recipe == "all_reps_mean" and default.coil_maps_acs_size is None

    @pytest.mark.parametrize(
        "knob", [{"coil_maps_recipe": "input_repetition"}, {"coil_maps_acs_size": 20}]
    )
    def test_the_recipe_and_acs_width_without_a_root_are_unread(self, knob):
        with pytest.raises(ValidationError, match=f"{next(iter(knob))} is read only"):
            DataConfigSchema(**_MAPS, **knob)

    @pytest.mark.parametrize(
        "knob", [{"coil_maps_recipe": "all_reps_median"}, {"coil_maps_acs_size": 0}]
    )
    def test_an_illegal_recipe_or_acs_width_raises(self, knob):
        with pytest.raises(ValidationError, match=next(iter(knob))):
            DataConfigSchema(**_MAPS, coil_maps_root="x", **knob)

    def test_an_unknown_missing_policy_raises(self):
        with pytest.raises(ValidationError, match="coil_maps_missing"):
            DataConfigSchema(**_MAPS, coil_maps_root="x", coil_maps_missing="recompute")

    @pytest.mark.parametrize(
        "override",
        [{"dataset_type": "kspace"}, {"pairing": {"single_contrast": False}}],
        ids=["other_dataset", "cross_contrast"],
    )
    def test_refused_where_nothing_reads_it(self, override):
        with pytest.raises(ValidationError, match="coil_maps_root is read only"):
            DataConfigSchema(**{**_MAPS, **override}, coil_maps_root="x")

    def test_a_coil_combine_is_refused(self):
        with pytest.raises(ValidationError, match="PHYSICAL coils"):
            DataConfigSchema(
                dataset_type="m4raw",
                target_mode="phase_aligned_mean",
                pairing={"single_contrast": True},
                coils={"processing_mode": "rss"},
                coil_maps_root="x",
            )


_KEEP = {
    "dataset_type": "kspace",
    "coils": {"processing_mode": "rss_image", "keep_measurement": "validation"},
    "coil_maps_root": "databases/m4raw/coil_maps",
}


class TestKeepMeasurement:
    """``coils.keep_measurement``: opt-in, typed, and only where its maps can be read."""

    def test_off_by_default(self):
        assert DataConfigSchema().coils.keep_measurement == "off"

    def test_accepted_on_the_kspace_route_with_a_store(self):
        cfg = DataConfigSchema(**_KEEP, coil_maps_acs_size=20)
        assert cfg.coils.keep_measurement == "validation" and cfg.coil_maps_acs_size == 20

    @pytest.mark.parametrize("value", ["yes", "train", True, 1])
    def test_an_unknown_value_raises(self, value):
        with pytest.raises(ValidationError, match="keep_measurement"):
            DataConfigSchema(**{**_KEEP, "coils": {"processing_mode": "rss_image", "keep_measurement": value}})

    @pytest.mark.parametrize(
        "override,need",
        [
            ({"dataset_type": "m4raw"}, "dataset_type: kspace"),
            ({"coils": {"processing_mode": "none", "keep_measurement": "validation"}}, "rss_image"),
            ({"coil_maps_root": None}, "data.coil_maps_root"),
            ({"coil_maps_missing": "estimate"}, "coil_maps_missing: raise"),
            ({"processing": {"enable_log_scaling": True}}, "enable_log_scaling: false"),
        ],
        ids=["other_route", "no_combine", "no_store", "loader_estimate", "log_scaled"],
    )
    def test_refused_without_what_it_reads(self, override, need):
        with pytest.raises(ValidationError, match=need):
            DataConfigSchema(**{**_KEEP, **override})

    def test_the_store_alone_stays_refused_on_the_kspace_route(self):
        with pytest.raises(ValidationError, match="coil_maps_root is read only"):
            DataConfigSchema(dataset_type="kspace", coil_maps_root="x")


_SELF_CAL_R2R = {
    **_ORDERED,
    "target_mode": "r2r",
    "val_target_mode": "phase_aligned_mean",
    "coils": {"processing_mode": "none"},
    "r2r_covariance_source": "self_calibrated",
}


class TestNoiseFitSupportPolicy:
    """Read only where a per-scan Sigma_n is fitted (NN#8)."""

    def test_band_by_default(self):
        assert DataConfigSchema().noise_fit_support_policy == "band"

    @pytest.mark.parametrize(
        "kwargs",
        [_SELF_CAL_R2R, {**_NULLSPACE, "r2r_whitening": "self_calibrated"}],
        ids=["r2r_self_calibrated", "nullspace_self_calibrated_whitener"],
    )
    def test_accepted_where_a_sigma_is_fitted(self, kwargs):
        assert (
            DataConfigSchema(**kwargs, noise_fit_support_policy="acs").noise_fit_support_policy
            == "acs"
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {
                **_ORDERED,
                "target_mode": "r2r",
                "val_target_mode": "phase_aligned_mean",
                "coils": {"processing_mode": "none"},
            },
            _NULLSPACE,
            {"target_mode": "phase_aligned_mean"},
        ],
        ids=["committed_r2r", "committed_whitener", "averaging"],
    )
    def test_refused_where_no_sigma_is_fitted(self, kwargs):
        with pytest.raises(ValidationError, match="noise_fit_support_policy is read only"):
            DataConfigSchema(**kwargs, noise_fit_support_policy="band")

    def test_an_unknown_policy_raises(self):
        with pytest.raises(ValidationError, match="noise_fit_support_policy"):
            DataConfigSchema(**_SELF_CAL_R2R, noise_fit_support_policy="whole")


class TestImageDomainCropOrPad:
    """fastMRI's 640-row k-space is resized to 320 x 320 through its image."""

    def test_unset_by_default(self):
        from spectramr.config.schemas.data import DataProcessingConfigSchema

        assert DataProcessingConfigSchema().image_domain_crop_or_pad is None

    def test_a_height_width_pair_is_accepted(self):
        from spectramr.config.schemas.data import DataProcessingConfigSchema

        cfg = DataProcessingConfigSchema(image_domain_crop_or_pad=[320, 320])
        assert cfg.image_domain_crop_or_pad == (320, 320)

    @pytest.mark.parametrize("value", [[320], [320, 320, 1], [0, 320], [320, -8]])
    def test_a_malformed_size_raises(self, value):
        from spectramr.config.schemas.data import DataProcessingConfigSchema

        with pytest.raises(ValidationError, match="image_domain_crop_or_pad"):
            DataProcessingConfigSchema(image_domain_crop_or_pad=value)


class TestSourceLayout:
    """``pairing.source_layout`` is read only by the M4Raw cross-contrast route."""

    def test_default_is_stacked(self) -> None:
        assert DataConfigSchema().pairing.source_layout == "stacked"

    @pytest.mark.parametrize("layout", ["separate", "target_only"])
    def test_accepted_on_the_cross_contrast_route(self, layout) -> None:
        cfg = DataConfigSchema(
            dataset_type="m4raw",
            pairing={"single_contrast": False, "source_layout": layout},
        )
        assert cfg.pairing.source_layout == layout

    @pytest.mark.parametrize(
        "data",
        [
            {"dataset_type": "m4raw", "pairing": {"single_contrast": True}},
            {"dataset_type": "kspace", "pairing": {"single_contrast": False}},
        ],
        ids=["single-contrast", "other-dataset"],
    )
    def test_separate_elsewhere_is_an_unread_knob(self, data) -> None:
        data = {**data, "pairing": {**data["pairing"], "source_layout": "separate"}}
        with pytest.raises(ValueError, match="source_layout"):
            DataConfigSchema(**data)

    def test_unknown_layout_raises(self) -> None:
        with pytest.raises(ValueError):
            DataConfigSchema(dataset_type="m4raw", pairing={"source_layout": "interleaved"})


class TestCrossContrastPairing:
    """``pairing.cross_contrast_source``/``cross_contrast_targets`` choose the m4raw pairs."""

    def test_t2_guided_flair_is_accepted(self) -> None:
        cfg = DataConfigSchema(
            dataset_type="m4raw",
            pairing={
                "single_contrast": False,
                "cross_contrast_source": "T2",
                "cross_contrast_targets": ["FLAIR"],
            },
        )
        assert cfg.pairing.cross_contrast_source == "T2"

    def test_the_manifest_filters_keep_their_meaning(self) -> None:
        """``contrasts`` filters manifest records on the single-contrast route (n2n, conex)."""
        cfg = DataConfigSchema(
            dataset_type="m4raw", pairing={"single_contrast": True, "contrasts": ["T1", "T2"]}
        )
        assert cfg.pairing.contrasts == ["T1", "T2"]

    @pytest.mark.parametrize(
        "pairing",
        [
            {"single_contrast": True, "cross_contrast_source": "T2"},
            {"single_contrast": True, "cross_contrast_targets": ["FLAIR"]},
        ],
        ids=["source", "targets"],
    )
    def test_single_contrast_route_reads_neither(self, pairing) -> None:
        with pytest.raises(ValueError, match="cross-contrast route"):
            DataConfigSchema(dataset_type="m4raw", pairing=pairing)

    @pytest.mark.parametrize("targets", [[], ["T2"]], ids=["empty", "source-as-target"])
    def test_targets_must_exclude_the_source(self, targets) -> None:
        with pytest.raises(ValueError, match="exclude"):
            DataConfigSchema(
                dataset_type="m4raw",
                pairing={
                    "single_contrast": False,
                    "cross_contrast_source": "T2",
                    "cross_contrast_targets": targets,
                },
            )

    def test_unknown_contrast_raises(self) -> None:
        with pytest.raises(ValueError):
            DataConfigSchema(
                dataset_type="m4raw",
                pairing={"single_contrast": False, "cross_contrast_source": "PD"},
            )


class TestPrefetchFactor:
    """``data.loader.prefetch_factor`` (#2673): "auto" or an int >= 1, else raise."""

    def test_explicit_int_is_kept(self) -> None:
        assert DataConfigSchema(loader={"prefetch_factor": 6}).loader.prefetch_factor == 6

    @pytest.mark.parametrize("bad", ["AUTO", "fast", "3", True, 0, -2, 2.5])
    def test_unknown_values_raise(self, bad: object) -> None:
        with pytest.raises(ValidationError, match="prefetch_factor"):
            DataConfigSchema(loader={"prefetch_factor": bad})

    @pytest.mark.parametrize("block", ["sampling", "loader"])
    def test_removed_subject_prefetch_key_raises(self, block: str) -> None:
        with pytest.raises(ValidationError, match="subject_prefetch"):
            DataConfigSchema(**{block: {"subject_prefetch": 4}})

    def test_removed_subject_prefetch_key_raises_from_yaml(self, tmp_path) -> None:
        from spectramr.config.settings import TrainingSettings

        path = tmp_path / "arm.yaml"
        path.write_text(
            "config_version: '1.0'\n"
            "model: {model_type: standard_unet, in_channels: 1, out_channels: 1}\n"
            "training: {training_mode: reconstruction, epochs: 1}\n"
            "optimization: {optimizer_type: adam, learning_rate: 0.001}\n"
            "logging: {log_dir: logs, tensorboard_enabled: false}\n"
            "data: {dataset_type: synthetic, sampling: {subject_prefetch: auto}}\n"
        )
        with pytest.raises(Exception, match="subject_prefetch"):
            TrainingSettings.from_yaml(str(path))


class TestInputRepetition:
    """``data.input_repetition``: rotate the M4Raw training input across repetitions."""

    _HONOURED: ClassVar[dict] = {
        "dataset_type": "m4raw",
        "target_mode": "phase_aligned_mean",
        "pairing": {"single_contrast": True},
    }

    def test_default_is_first(self) -> None:
        assert DataConfigSchema().input_repetition == "first"

    def test_random_is_accepted_where_the_loader_rotates(self) -> None:
        cfg = DataConfigSchema(**self._HONOURED, input_repetition="random")
        assert cfg.input_repetition == "random"

    def test_unknown_value_raises(self) -> None:
        with pytest.raises(ValidationError, match="input_repetition"):
            DataConfigSchema(**self._HONOURED, input_repetition="last")

    @pytest.mark.parametrize(
        ("override", "fragment"),
        [
            ({"dataset_type": "kspace"}, "one acquisition per slice"),
            ({"target_mode": "complex_mean"}, "not phase_aligned_mean"),
            ({"use_repetitions": False}, "use_repetitions=False"),
            ({"pairing": {"single_contrast": False}}, "cross-contrast"),
            ({"nex_target_exclude_input": True}, "leave-one-out"),
            ({"coil_maps_root": "/maps"}, "coil maps"),
        ],
    )
    def test_random_raises_where_it_would_go_unread(self, override, fragment) -> None:
        with pytest.raises(ValidationError, match=fragment):
            DataConfigSchema(**{**self._HONOURED, **override}, input_repetition="random")

    def test_random_under_rep_pair_is_honoured(self) -> None:
        """P16: an ordered pair is drawn; the 135 phase_aligned_mean arms stay legal too."""
        cfg = DataConfigSchema(
            **{**self._HONOURED, "target_mode": "rep_pair"},
            nex_target_exclude_input=True,
            input_repetition="random",
        )
        assert cfg.input_repetition == "random"

    def test_random_under_rep_pair_refuses_an_n2n_pairing(self) -> None:
        with pytest.raises(ValidationError, match="n2n_pairing"):
            DataConfigSchema(
                **{**self._HONOURED, "target_mode": "rep_pair"},
                nex_target_exclude_input=True,
                input_repetition="random",
                n2n_pairing="random_pair",
            )


class TestSameRepetitionRandomAllOtherReps:
    """The k-space filling cohort block: train one drawn repetition, validate against the rest."""

    _BLOCK: ClassVar[dict] = {
        "dataset_type": "m4raw",
        "pairing": {"single_contrast": True},
        "target_mode": "same_repetition",
        "input_repetition": "random",
        "nex_target_exclude_input": True,
        "val_target_mode": "all_other_reps",
        "use_repetitions": True,
    }

    def test_the_declared_block_loads(self) -> None:
        cfg = DataConfigSchema(**self._BLOCK)
        assert (cfg.target_mode, cfg.input_repetition, cfg.val_target_mode) == (
            "same_repetition",
            "random",
            "all_other_reps",
        )

    @pytest.mark.parametrize(
        ("override", "fragment"),
        [
            ({"use_repetitions": False}, "use_repetitions=False"),
            ({"pairing": {"single_contrast": False}}, "cross-contrast"),
            ({"coil_maps_root": "/maps"}, "coil maps"),
            ({"n2n_pairing": "random_pair"}, "n2n_pairing"),
            ({"dataset_type": "kspace"}, "one acquisition per slice"),
            ({"coils": {"processing_mode": "rss"}}, "target_alt"),
            ({"nex_target_exclude_input": False}, "nex_target_exclude_input"),
        ],
    )
    def test_the_neighbours_stay_refused(self, override, fragment) -> None:
        with pytest.raises(ValidationError, match=fragment):
            DataConfigSchema(**{**self._BLOCK, **override})


class TestAllOtherReps:
    """``val_target_mode: all_other_reps``: input at rep 0, every other rep a reference."""

    _BASE: ClassVar[dict] = {
        "dataset_type": "m4raw",
        "target_mode": "rep_pair",
        "pairing": {"single_contrast": True},
    }

    def test_with_leave_one_out_loads(self) -> None:
        cfg = DataConfigSchema(
            **self._BASE, nex_target_exclude_input=True, val_target_mode="all_other_reps"
        )
        assert cfg.val_target_mode == "all_other_reps"

    def test_a_coil_combine_raises(self) -> None:
        """The validation coil transforms rewrite target but not target_alt."""
        with pytest.raises(ValidationError, match="target_alt"):
            DataConfigSchema(
                **self._BASE,
                nex_target_exclude_input=True,
                val_target_mode="all_other_reps",
                coils={"processing_mode": "rss"},
            )

    def test_without_leave_one_out_raises(self) -> None:
        with pytest.raises(ValidationError, match="all_other_reps"):
            DataConfigSchema(
                **{**self._BASE, "target_mode": "phase_aligned_mean"},
                val_target_mode="all_other_reps",
            )


_SINGLE = {"dataset_type": "m4raw", "pairing": {"single_contrast": True}}


class TestN2NPairing:
    """``n2n_pairing``: each pairing names the training target_mode it draws from."""

    @pytest.mark.parametrize(
        ("pairing", "kwargs"),
        [
            (
                "ordered",
                {
                    "target_mode": "r2r",
                    "val_target_mode": "phase_aligned_mean",
                    "coils": {"processing_mode": "none"},
                },
            ),
            ("ordered", {k: v for k, v in _NULLSPACE.items() if k != "n2n_pairing"}),
            ("random_pair", {"target_mode": "rep_pair", "nex_target_exclude_input": True}),
            (
                "one_vs_rest_mean",
                {"target_mode": "phase_aligned_mean", "nex_target_exclude_input": True},
            ),
        ],
    )
    def test_accepted_with_the_target_it_draws_from(self, pairing, kwargs):
        cfg = DataConfigSchema(**{**_SINGLE, **kwargs}, n2n_pairing=pairing)
        assert cfg.n2n_pairing == pairing

    # One planted violation per rule the validator enforces.
    @pytest.mark.parametrize(
        ("kwargs", "reason"),
        [
            (
                {
                    "dataset_type": "kspace",
                    "target_mode": "rep_pair",
                    "nex_target_exclude_input": True,
                },
                "never publishes a repetition stack",
            ),
            ({**_SINGLE, "use_repetitions": False}, "loads only the first repetition"),
            (
                {
                    "dataset_type": "m4raw",
                    "pairing": {"single_contrast": False},
                    "target_mode": "rep_pair",
                    "nex_target_exclude_input": True,
                },
                "only the single-contrast route",
            ),
            (
                {**_SINGLE, "target_mode": "phase_aligned_mean", "nex_target_exclude_input": True},
                "draws from what target_mode",
            ),
        ],
    )
    def test_refused_where_it_would_be_unread(self, kwargs, reason):
        with pytest.raises(ValidationError, match=reason):
            DataConfigSchema(**kwargs, n2n_pairing="random_pair")

    def test_the_mean_of_the_others_needs_leave_one_out(self):
        with pytest.raises(ValidationError, match="nex_target_exclude_input"):
            DataConfigSchema(
                **_SINGLE, target_mode="phase_aligned_mean", n2n_pairing="one_vs_rest_mean"
            )

    def test_an_unknown_pairing_is_refused(self):
        with pytest.raises(ValidationError):
            DataConfigSchema(**_SINGLE, target_mode="rep_pair", n2n_pairing="bogus")

    def test_off_by_default(self):
        assert DataConfigSchema().n2n_pairing is None


class TestNexShiftStoreKnobs:
    """``nex_shift_root`` / ``nex_shifts_missing`` (#2977): read only by a registering run."""

    def test_a_store_with_registration_is_accepted(self) -> None:
        cfg = DataConfigSchema(
            nex_registration="translation", nex_shift_root="databases/m4raw/nex_shifts"
        )
        assert cfg.nex_shifts_missing == "raise"
        assert DataConfigSchema().nex_shift_root is None

    def test_a_store_without_registration_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="nex_registration: translation"):
            DataConfigSchema(nex_shift_root="databases/m4raw/nex_shifts")

    def test_a_missing_policy_without_a_store_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="nex_shifts_missing"):
            DataConfigSchema(nex_registration="translation", nex_shifts_missing="estimate")

    def test_an_unknown_policy_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            DataConfigSchema(
                nex_registration="translation", nex_shift_root="x", nex_shifts_missing="skip"
            )


class TestNoiseCovarianceStoreKnobs:
    """``noise_covariance_root`` / ``noise_covariance_missing`` (#3117): read only where Sigma_n is fitted."""

    def test_a_store_on_a_self_calibrated_arm_is_accepted(self) -> None:
        cfg = DataConfigSchema(**_SELF_CAL_R2R, noise_covariance_root="databases/m4raw/noise_covariance")
        assert cfg.noise_covariance_missing == "raise"
        assert DataConfigSchema().noise_covariance_root is None

    def test_a_store_where_nothing_fits_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="noise_covariance_root holds"):
            DataConfigSchema(noise_covariance_root="databases/m4raw/noise_covariance")

    def test_a_missing_policy_without_a_store_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="noise_covariance_missing is read only"):
            DataConfigSchema(**_SELF_CAL_R2R, noise_covariance_missing="fit")

    def test_an_unknown_policy_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            DataConfigSchema(
                **_SELF_CAL_R2R, noise_covariance_root="x", noise_covariance_missing="estimate"
            )
class TestPairingUnpairedTrainingSchema:
    def test_disjoint_without_unpaired_training_raises(self):
        with pytest.raises(ValidationError, match="disjoint_subjects"):
            DataPairingConfigSchema(disjoint_subjects=True)
        assert DataPairingConfigSchema(unpaired_training=True, disjoint_subjects=True)


class TestM4RawRouteRefusesSvd:
    """``dataset_type: m4raw`` applies no SVD compression, so ``svd`` is refused at load (#392)."""

    def test_the_authored_coil_mode_raises(self) -> None:
        with pytest.raises(ValidationError, match="applies no SVD coil compression"):
            DataConfigSchema(dataset_type="m4raw", coils={"processing_mode": "svd"})

    def test_the_mode_derived_from_the_unified_block_raises(self) -> None:
        from spectramr.config.schemas.loader import _sync_coil_processing_to_legacy

        raw = {
            "data": {"dataset_type": "m4raw"},
            "physics": {"coil_processing": {"compression": {"method": "svd"}}},
        }
        data = _sync_coil_processing_to_legacy(raw)["data"]
        with pytest.raises(ValidationError, match="applies no SVD coil compression"):
            DataConfigSchema(**data)

    def test_the_legacy_flat_spelling_raises(self) -> None:
        with pytest.raises(ValidationError, match=r"data\.coils\.processing_mode"):
            DataConfigSchema(dataset_type="m4raw", coil_processing_mode="svd")

    def test_every_m4raw_alias_raises(self) -> None:
        from spectramr.config.schemas.data import DATASET_TYPE_ALIASES

        aliases = [k for k, v in DATASET_TYPE_ALIASES.items() if v == "m4raw"]
        assert aliases
        for alias in aliases:
            with pytest.raises(ValidationError, match="applies no SVD coil compression"):
                DataConfigSchema(dataset_type=alias, coils={"processing_mode": "svd"})

    def test_the_m4raw_preset_no_longer_injects_svd(self) -> None:
        assert DataConfigSchema(dataset_type="m4raw").coils.processing_mode == "none"

    def test_svd_on_the_kspace_route_still_loads(self) -> None:
        cfg = DataConfigSchema(dataset_type="kspace", coils={"processing_mode": "svd"})
        assert cfg.coils.processing_mode == "svd"


class TestStackedCombine:
    """``pairing.stacked_combine`` is read only on the stacked M4Raw rss_image route."""

    _ROUTE: ClassVar[dict] = {"dataset_type": "m4raw", "coils": {"processing_mode": "rss_image"}}

    def test_default_is_joint(self) -> None:
        assert DataConfigSchema().pairing.stacked_combine == "joint"

    def test_accepted_on_the_stacked_rss_image_route(self) -> None:
        cfg = DataConfigSchema(**self._ROUTE, pairing={"stacked_combine": "per_contrast"})
        assert cfg.pairing.stacked_combine == "per_contrast"

    @pytest.mark.parametrize(
        "override",
        [
            {"pairing": {"single_contrast": True}},
            {"pairing": {"source_layout": "separate"}},
            {"coils": {"processing_mode": "none"}},
            {"dataset_type": "kspace"},
        ],
        ids=["single-contrast", "separate-layout", "no-combine", "other-dataset"],
    )
    def test_off_route_is_an_unread_knob(self, override) -> None:
        pairing = {"stacked_combine": "per_contrast", **override.get("pairing", {})}
        data = {**self._ROUTE, **override, "pairing": pairing}
        with pytest.raises(ValueError, match="stacked_combine"):
            DataConfigSchema(**data)

    def test_unknown_value_raises(self) -> None:
        with pytest.raises(ValueError):
            DataConfigSchema(**self._ROUTE, pairing={"stacked_combine": "mean"})


class TestValidationRunsOnFullVolumes:
    """Validation always loads whole volumes, so a patch val sampler would be an inert knob."""

    def test_val_uniform_sampler_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"data\.modes\.val\.sampler\.type"):
            DataConfigSchema(modes={"val": {"sampler": {"type": "uniform"}}})

    def test_val_block_without_a_type_is_rejected_too(self) -> None:
        # ModeSamplerSchema defaults to 'uniform', so an untyped val block asks for patches.
        with pytest.raises(ValidationError, match="full volumes"):
            DataConfigSchema(modes={"val": {"sampler": {"shuffle": False}}})

    def test_val_full_sampler_accepted(self) -> None:
        cfg = DataConfigSchema(modes={"val": {"sampler": {"type": "full"}}})
        assert cfg.resolve_mode("val").sampler.type == "full"

    def test_derived_val_is_full(self) -> None:
        assert DataConfigSchema().resolve_mode("val").sampler.type == "full"


# -- data.coils.whitening ------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["svd", "rss_image", "flatten"])
def test_whitening_under_a_combining_coil_mode_raises(mode) -> None:
    with pytest.raises(ValidationError, match="Set processing_mode: none"):
        DataConfigSchema(
            dataset_type="m4raw",
            coils=CoilsConfigSchema(processing_mode=mode, whitening={"enabled": True}),
        )


def test_the_scan_source_without_a_store_raises() -> None:
    with pytest.raises(ValidationError, match=r"set data\.noise_covariance_root"):
        DataConfigSchema(
            dataset_type="m4raw",
            coils=CoilsConfigSchema(
                whitening=CoilWhiteningConfigSchema(enabled=True, source="scan")
            ),
        )


def test_the_scan_source_refuses_a_per_worker_fit(tmp_path) -> None:
    with pytest.raises(ValidationError, match="every DataLoader worker"):
        DataConfigSchema(
            dataset_type="m4raw",
            noise_covariance_root=str(tmp_path),
            noise_covariance_missing="fit",
            coils=CoilsConfigSchema(
                whitening=CoilWhiteningConfigSchema(enabled=True, source="scan")
            ),
        )


def test_the_scan_source_with_a_store_loads(tmp_path) -> None:
    data = DataConfigSchema(
        dataset_type="m4raw",
        noise_covariance_root=str(tmp_path),
        coils=CoilsConfigSchema(whitening=CoilWhiteningConfigSchema(enabled=True, source="scan")),
    )
    assert data.coils.whitening.source == "scan"


def test_whitening_refuses_log_compressed_kspace() -> None:
    """Scoring unwhitens the k-space; log1p does not commute with the coil mix."""
    with pytest.raises(ValidationError, match="enable_log_scaling: false"):
        DataConfigSchema(
            dataset_type="m4raw",
            processing={"enable_log_scaling": True},
            coils=CoilsConfigSchema(whitening={"enabled": True}),
        )


@pytest.mark.parametrize("dataset_type", ["kspace", "nifti"])
def test_whitening_with_the_committed_matrix_off_m4raw_raises_at_load(dataset_type) -> None:
    with pytest.raises(ValidationError, match="whitens with the M4Raw noise covariance"):
        DataConfigSchema(
            dataset_type=dataset_type,
            coils=CoilsConfigSchema(whitening={"enabled": True, "source": "committed"}),
        )


def test_whitening_refuses_the_n2n_repetition_stack_at_load() -> None:
    with pytest.raises(ValidationError, match="repetition stack"):
        DataConfigSchema(
            dataset_type="m4raw",
            target_mode="rep_pair",
            nex_target_exclude_input=True,
            n2n_pairing="random_pair",
            coils=CoilsConfigSchema(whitening={"enabled": True}),
        )


# -- data.coils.dropout / eval_keep --------------------------------------------------------


@pytest.mark.parametrize("keep", [[], [0, 0], [-1, 2], [True, 1]])
def test_an_illegal_eval_keep_raises(keep) -> None:
    with pytest.raises(ValidationError, match="eval_keep must"):
        CoilsConfigSchema(eval_keep=keep)


@pytest.mark.parametrize("probability", [-0.1, 1.0])
def test_a_dropout_probability_outside_the_unit_interval_raises(probability) -> None:
    with pytest.raises(ValidationError):
        CoilsConfigSchema(dropout={"probability": probability})


def test_min_coils_without_a_dropout_probability_raises() -> None:
    with pytest.raises(ValidationError, match="min_coils is read only"):
        CoilsConfigSchema(dropout={"min_coils": 3})


@pytest.mark.parametrize("coils", [{"dropout": {"probability": 0.2}}, {"eval_keep": [0, 1]}])
@pytest.mark.parametrize("mode", ["svd", "rss_image"])
def test_a_coil_subset_under_a_combining_coil_mode_raises(mode, coils) -> None:
    with pytest.raises(ValidationError, match="drop physical coils"):
        CoilsConfigSchema(processing_mode=mode, **coils)


def test_a_coil_subset_with_the_repetition_stack_raises() -> None:
    with pytest.raises(ValidationError, match="do not subset the repetition stack"):
        DataConfigSchema(
            **_SINGLE,
            target_mode="rep_pair",
            nex_target_exclude_input=True,
            n2n_pairing="random_pair",
            coils={"eval_keep": [0, 1]},
        )


def test_the_coil_subset_defaults_declare_nothing() -> None:
    coils = CoilsConfigSchema()
    assert not coils.subsets_coils() and coils.eval_keep is None


def test_eval_keep_is_scored_against_the_full_coil_target_by_default() -> None:
    assert CoilsConfigSchema(eval_keep=[0, 1]).eval_keep_reference == "full"
    assert CoilsConfigSchema(eval_keep=[0, 1], eval_keep_reference="subset").eval_keep_reference == "subset"


def test_an_eval_keep_reference_without_eval_keep_raises() -> None:
    with pytest.raises(ValidationError, match="eval_keep_reference is read only with eval_keep"):
        CoilsConfigSchema(eval_keep_reference="full")


def test_an_unknown_eval_keep_reference_raises() -> None:
    with pytest.raises(ValidationError, match="eval_keep_reference"):
        CoilsConfigSchema(eval_keep=[0, 1], eval_keep_reference="kept")


_EXPERIMENTS = Path(__file__).resolve().parents[4] / "experiments"
_DEAD_DATA_KEY = re.compile(r"^\s*(known_dataset):", re.MULTILINE)
# Arms outside inprogress/ and templates/ that still declare `known_dataset`; this set only shrinks.
_DEAD_DATA_KEY_BASELINE = frozenset(
    {
        "active/experiment_26_vision_mamba.yaml",
        "active/experiment_32b_ldm_ulf_to_hf.yaml",
        "training/pathology_synthesis/exp_201_bloch_perturbation_multicontrast.yaml",
        "training/physics/experiment_135_bloch_real.yaml",
        "training/physics/experiment_136_div_free_real.yaml",
        "validated/experiment_06_trellis_cascaded_diffusion.yaml",
        "validated/experiment_43_rectified_flow.yaml",
        "validated/experiment_53_rectified_flow.yaml",
        "validated/experiment_55_implicit_continuous_super_resolution.yaml",
        "validated/experiment_67_unetr_volumetric_reconstruction.yaml",
        "validated/experiment_77_padnet_multicontrast.yaml",
    }
)


def _dead_data_key_problems(found: set[str], baseline: frozenset[str]) -> list[str]:
    """Files that newly carry a dead key, and baselined files that no longer do."""
    new = [f"new: {f}" for f in sorted(found - baseline)]
    stale = [f"stale baseline entry (shrink it): {f}" for f in sorted(baseline - found)]
    return new + stale


def test_dead_data_keys_only_fall() -> None:
    found = {
        p.relative_to(_EXPERIMENTS).as_posix()
        for p in tracked_yamls(_EXPERIMENTS)
        # experiments/results/ holds run output trees (copies of the corpus), not corpus
        if p.relative_to(_EXPERIMENTS).parts[0] != "results"
        and _DEAD_DATA_KEY.search(p.read_text(encoding="utf-8"))
    }
    assert not _dead_data_key_problems(found, _DEAD_DATA_KEY_BASELINE)


def test_a_dead_key_in_a_new_file_is_reported() -> None:
    found = set(_DEAD_DATA_KEY_BASELINE) | {"inprogress/x/new_arm.yaml"}
    assert _dead_data_key_problems(found, _DEAD_DATA_KEY_BASELINE) == ["new: inprogress/x/new_arm.yaml"]


def test_a_baselined_file_that_lost_its_key_is_reported() -> None:
    gone = "validated/experiment_43_rectified_flow.yaml"
    found = set(_DEAD_DATA_KEY_BASELINE) - {gone}
    assert _dead_data_key_problems(found, _DEAD_DATA_KEY_BASELINE) == [f"stale baseline entry (shrink it): {gone}"]


@pytest.mark.parametrize("bad", [0, -1])
def test_samples_per_volume_below_one_raises_naming_the_field(bad):
    from spectramr.config.schemas.data import DataSamplingConfigSchema

    with pytest.raises(ValueError, match="samples_per_volume"):
        DataSamplingConfigSchema(samples_per_volume=bad)


class TestDomainOutput:
    """``data.domain.output``: one vocabulary, each value read by the route that declares it."""

    def test_default_domain_loads(self) -> None:
        from spectramr.config.schemas.data.split_domain import DataDomainConfigSchema

        domain = DataDomainConfigSchema()
        assert domain.output == "image" and domain.graph_type is None

    @pytest.mark.parametrize("output", ["image", "kspace"])
    def test_graph_type_needs_a_graph_output(self, output: str) -> None:
        from spectramr.config.schemas.data.split_domain import DataDomainConfigSchema

        with pytest.raises(ValidationError, match="graph_type='grid_4' is read only with"):
            DataDomainConfigSchema(output=output, graph_type="grid_4")

    @pytest.mark.parametrize("artifact", [None, "kspace"])
    def test_graph_needs_an_image_input_artifact(self, artifact: str | None) -> None:
        from spectramr.config.schemas.data.split_domain import DataDomainConfigSchema

        with pytest.raises(ValidationError, match=r"needs data\.domain\.input_artifact"):
            DataDomainConfigSchema(output="graph", input_artifact=artifact)

    def test_unbuilt_graph_type_and_hybrid_are_not_offered(self) -> None:
        from spectramr.config.schemas.data.split_domain import DataDomainConfigSchema

        with pytest.raises(ValidationError, match="graph_type"):
            DataDomainConfigSchema(
                output="graph", input_artifact="nifti_reconstructed", graph_type="learned"
            )
        with pytest.raises(ValidationError, match="output"):
            DataDomainConfigSchema(output="hybrid")

    @pytest.mark.parametrize("output", ["kspace_complex", "kspace_2ch"])
    def test_preprocessed_conversions_load_on_the_preprocessed_route(self, output: str) -> None:
        cfg = DataConfigSchema(dataset_type="preprocessed", domain={"output": output})
        assert cfg.domain.output == output

    @pytest.mark.parametrize("output", ["kspace_complex", "kspace_2ch"])
    def test_preprocessed_conversions_are_refused_elsewhere(self, output: str) -> None:
        with pytest.raises(ValidationError, match="only dataset_type 'preprocessed' performs"):
            DataConfigSchema(dataset_type="kspace", domain={"output": output})

    @pytest.mark.parametrize(
        "domain",
        [{}, {"input_artifact": "kspace"}, {"input_artifact": "rss", "target_artifact": "kspace"}],
    )
    def test_preprocessed_image_output_over_kspace_files_is_refused(self, domain: dict) -> None:
        with pytest.raises(ValidationError, match="output: image would deliver k-space"):
            DataConfigSchema(dataset_type="preprocessed", domain=domain)

    def test_preprocessed_image_output_over_image_files_loads(self) -> None:
        domain = {"input_artifact": "nifti_reconstructed", "target_artifact": "nifti_reconstructed"}
        cfg = DataConfigSchema(dataset_type="preprocessed", domain=domain)
        assert cfg.domain.output == "image"

    def test_graph_is_refused_while_nothing_reads_it(self) -> None:
        with pytest.raises(ValidationError, match=r"no model or strategy reads batch\['graph'\]"):
            DataConfigSchema(
                dataset_type="preprocessed",
                domain={"output": "graph", "input_artifact": "nifti_reconstructed"},
            )


_TASK_TEMPLATES = _EXPERIMENTS / "training" / "tasks"


@pytest.mark.parametrize(
    "template",
    sorted(
        p.name
        for p in tracked_yamls(_TASK_TEMPLATES)
        if "config_version: '1.0'" in p.read_text(encoding="utf-8")
    ),
)
def test_migrated_task_templates_load(template: str) -> None:
    from spectramr.config.settings import TrainingSettings

    TrainingSettings.from_yaml(_TASK_TEMPLATES / template)

class TestPluginDatasetTypeCollation:
    """A plugin dataset_type has no auto-selected collation, so the config must name one."""

    @pytest.fixture(autouse=True)
    def _plugin_type(self, monkeypatch):
        import spectramr.core.dataset_type_names as names
        import spectramr.plugins as plugins

        monkeypatch.setattr(names, "registered_dataset_types", lambda: frozenset({"my_plugin"}))
        monkeypatch.setattr(plugins, "discover_plugins", lambda group: None)

    def test_unset_strategy_is_refused_at_load_naming_the_knob(self) -> None:
        with pytest.raises(ValidationError, match=r"set data\.collation\.strategy"):
            DataConfigSchema(dataset_type="my_plugin")

    def test_a_declared_strategy_or_slab_mode_loads(self) -> None:
        cfg = DataConfigSchema(dataset_type="my_plugin", collation={"strategy": "robust"})
        assert cfg.collation.strategy == "robust"
        cfg = DataConfigSchema(dataset_type="my_plugin", sampling={"enable_slab_mode": True})
        assert cfg.dataset_type == "my_plugin"

    def test_the_refusal_names_only_strategies_the_build_accepts(self) -> None:
        import re

        from spectramr.config.schemas.collation import CollationConfigSchema
        from spectramr.data.collation.strategy_selector import CollationStrategySelector

        with pytest.raises(ValidationError) as caught:
            DataConfigSchema(dataset_type="my_plugin")
        (listed,) = re.findall(r"strategy to one of \[([^\]]*)\]", str(caught.value))
        named = re.findall(r"'(\w+)'", listed)
        assert named
        for strategy in named:
            CollationStrategySelector.select_strategy(
                CollationConfigSchema(strategy=strategy, log_strategy_selection=False), "my_plugin"
            )

    def test_a_strategy_the_build_refuses_is_refused_at_load(self) -> None:
        from spectramr.config.schemas.collation import CollationConfigSchema
        from spectramr.data.collation.strategy_selector import CollationStrategySelector

        with pytest.raises(ValueError, match="not compatible"):
            CollationStrategySelector.select_strategy(
                CollationConfigSchema(strategy="image", log_strategy_selection=False), "my_plugin"
            )
        with pytest.raises(ValidationError, match="not compatible"):
            DataConfigSchema(dataset_type="my_plugin", collation={"strategy": "image"})


_CHI = {
    "enabled": True,
    "target_maps": ["chi"],
    "input_source": "contrasts",
    "voxel_size_mm": [1.0, 1.0, 2.0],
    "field_direction": [0.0, 0.0, 1.0],
}


def test_a_susceptibility_target_states_its_geometry():
    from spectramr.config.schemas.data import QuantitativeConfigSchema

    block = QuantitativeConfigSchema(**_CHI)
    assert block.voxel_size_mm == (1.0, 1.0, 2.0) and block.field_direction == (0.0, 0.0, 1.0)


@pytest.mark.parametrize(
    ("plant", "says"),
    [
        ({"field_direction": None}, "requires"),
        ({"voxel_size_mm": None}, "requires"),
        ({"field_direction": [0.0, 1.0, 1.0]}, "unit vector"),
        ({"voxel_size_mm": [1.0, 0.0, 1.0]}, "positive"),
        ({"target_maps": ["chi", "t1"]}, "only map"),
        ({"units": "normalized"}, "physical"),
        ({"target_maps": ["t1"]}, "chi only"),
    ],
)
def test_planted_a_susceptibility_geometry_the_schema_refuses(plant, says):
    from spectramr.config.schemas.data import QuantitativeConfigSchema

    with pytest.raises(ValidationError, match=says):
        QuantitativeConfigSchema(**{**_CHI, **plant})
