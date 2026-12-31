"""Model/strategy channel traits."""

from typing import Any


class ChannelTraitSupport:
    """Model/strategy channel traits."""

    # Models whose out_channels do not need to match in_channels
    # (e.g. evidential heads emit extra parameters per pixel).
    # TODO: replace with registry metadata once ModelRegistry exposes
    # per-entry channel-relation hints.
    _OUT_CHANNELS_INDEPENDENT_MODELS: frozenset[str] = frozenset(
        {
            "evidential_unet",
            # FNO reconstructs a (1- or 2-ch) image/k-space estimate whose
            # channel count is independent of the input coil count — an
            # svd(num_virtual_coils=4)→8-ch INPUT still maps to a 2-ch complex
            # reconstruction OUTPUT, so out_channels must not be checked
            # against the coil-derived expectation.
            "fno",
        }
    )

    @staticmethod
    def _strategy_predicts_distribution_params(config: Any) -> bool:
        """Whether the resolved strategy declares a distribution head (``[mean, logvar]``, ...).

        The same ``predicts_distribution_params`` class flag the train-step width
        guard and the visualization reducer read, so the audit cannot disagree with them.
        """
        from spectramr.domain.exceptions import ConfigurationError
        from spectramr.infrastructure.training.strategy_factory import declared_strategy_class

        try:
            strategy_cls = declared_strategy_class(config)
        except ConfigurationError:
            return False  # the strategy-registry check reports the unresolvable name
        return bool(getattr(strategy_cls, "predicts_distribution_params", False))

    # Models whose strategy concatenates an extra reference / conditioning
    # tensor onto the input at runtime, so model.in_channels does NOT match
    # the dataset's per-sample channel count. The audit can't see the
    # runtime concat, so it skips the in_channels check for these models
    # and emits an info-severity result instead of an error.
    #: Model types that *may* concatenate a runtime conditioning tensor onto
    #: the input. Membership is NECESSARY, not sufficient (#1387): for
    #: ``kspace_cold_diffusion`` the answer also depends on the backbone, so
    #: ask :meth:`_expects_input_concat` rather than testing this set directly.
    #: Testing it directly is what waived four channel checks on the six
    #: internal-DC arms, which concatenate nothing.
    _INPUT_CONCAT_MODELS: frozenset[str] = frozenset(
        {
            "disentangled_mri",  # guided_sr_strategy concats HF_reference
            "kspace_cold_diffusion",  # diffusion strategy MAY concat S-maps
        }
    )

    # Models that consume PAIRED-CONTRAST input — channels are doubled
    # because the M4Raw cross-contrast loader concatenates source + target
    # contrasts along the coil axis (single_contrast=false). The expected
    # channel count is therefore 2 × (single-contrast count). Used by  # noqa: RUF003
    # ``universal_multitask_dual`` (Pattern B fusion) so the
    # ``domain_alignment`` audit doesn't fire on the doubled in/out_channels.
    _PAIRED_CONTRAST_MODELS: frozenset[str] = frozenset(
        {
            "universal_multitask_dual",
            # ``kspace_cold_diffusion`` with ``dataset_type: m4raw`` and
            # ``single_contrast: false`` consumes [T1 || target] along the
            # coil axis (e.g. cross-contrast cold diffusion using T1 as a
            # fully-sampled prior), so per-sample channels are doubled.
            "kspace_cold_diffusion",
        }
    )

    def _is_paired_contrast(self, config: Any, model_type: str | None) -> bool:
        """Resolve whether this arm's loader actually fuses two contrasts.

        Membership in ``_PAIRED_CONTRAST_MODELS`` is NECESSARY but not
        SUFFICIENT for ``kspace_cold_diffusion``: the set's own comment already
        scopes that entry to ``dataset_type: m4raw`` with
        ``single_contrast: false``. That scope is real, not decorative —
        ``single_contrast`` is consumed by exactly one dataset
        (``M4RawRepetitionDataset``), which ``dataset_instantiator`` registers
        for ``dataset_type: m4raw`` alone, and nothing else in the data layer
        pairs contrasts. Testing membership directly is what re-exempted the
        six arms of #1387 at the two sites below: four declare
        ``dataset_type: kspace`` and two declare ``single_contrast: true``, so
        none of them pairs anything.

        ``universal_multitask_dual`` is deliberately left as bare membership —
        membership IS the answer for its Pattern B fusion, and it is outside
        #1387's scope. Do not fold it in without measuring its own arms.
        """
        if model_type not in self._PAIRED_CONTRAST_MODELS:
            return False
        if model_type != "kspace_cold_diffusion":
            return True

        # Bare attribute reads, NOT ``getattr(..., <default>)``. Both leaves are
        # declared fields on the schema (``data.dataset_type``,
        # ``data.pairing.single_contrast``), so on a real config a default is
        # unreachable — and a defaulting read is precisely the shape that
        # silently disabled ``rule_spatial_rank`` when its leaf moved into a
        # sub-block (see the same warning in
        # ``data/builders/dataset_instantiator.py``). Fail loud instead; a
        # fixture that cannot answer this is a fixture that does not model the
        # config the check runs on.
        return str(config.data.dataset_type) == "m4raw" and not config.data.pairing.single_contrast

    @staticmethod
    def _conditions_on_input(config: Any) -> bool:
        """``training.diffusion.condition_on_input`` on a non-cold, non-latent arm.

        Mirrors the gate in ``DiffusionTrainingStrategy._maybe_condition_on_input``:
        the concat is a no-op for cold and latent diffusion, so those arms keep the
        loaded width.
        """
        training = getattr(config, "training", None)
        diffusion = getattr(training, "diffusion", None)
        if diffusion is None or getattr(diffusion, "condition_on_input", None) is not True:
            return False
        # The strategy decides cold and latent from ``model.model_type``
        # (``KspaceMixin._is_cold_diffusion``, ``DiffusionTrainingStrategy
        # ._is_latent_diffusion``), not from ``training.diffusion``; read the
        # same source so the two cannot disagree on one arm.
        model_type = str(getattr(getattr(config, "model", None), "model_type", "") or "").lower()
        if "kspace_cold_diffusion" in model_type:
            return False
        if model_type in {"latent_diffusion", "latent_gaussian_diffusion", "ldm"}:
            return False
        return not ("latent" in model_type and "diffusion" in model_type)

    def _expects_input_concat(self, model: Any) -> bool:
        """Does this arm actually concatenate a conditioning tensor onto the input?

        Replaces the raw ``model_type in self._INPUT_CONCAT_MODELS`` test at
        every consumer (#1387). ``model`` is the ``config.model`` block, never a
        built module.

        ``model_type`` alone was never the invariant. For
        ``kspace_cold_diffusion`` the generator resolves S-map concatenation as
        ``condition_with_smaps AND backbone_type not in _INTERNAL_DC_BACKBONES``
        -- so the six ``diff_varnet`` / ``diff_varnet_kan`` arms are built at
        ``1x`` and concatenate nothing, yet the bare set test exempted them from
        the in_channels checks anyway. A declared/actual channel mismatch on
        those arms passed the audit and crashed at the first training batch.

        The conjunction is NOT restated here: it is imported from the generator,
        which owns it (CLAUDE.md #17). Re-listing the backbone names in this
        file would make the auditor a second resolver of the same rule -- the
        precise defect shape #1346 / #1453 had just been fixed.

        The import is function-local because it is the house style for
        ``spectramr.models`` reads in this module (ten existing sites) and keeps
        model construction out of the auditor's import graph.
        ``infrastructure -> models`` is an inward edge, so NN5 permits it.
        """
        model_type = getattr(model, "model_type", None)
        if model_type not in self._INPUT_CONCAT_MODELS:
            return False
        if model_type == "kspace_cold_diffusion":
            from spectramr.models.generators.kspace_cold_diffusion_generator import (
                config_expects_smaps_concat,
            )

            return config_expects_smaps_concat(getattr(model, "model_kwargs", None))
        # ``disentangled_mri``: guided_sr_strategy concats HF_reference
        # unconditionally, so membership IS the answer there.
        return True

    @staticmethod
    def _channels_per_virtual_coil(model_type: str | None) -> int:
        """1 for a network that counts complex coil images, else 2 (real and imaginary)."""
        from spectramr.models.registry import get_model_class

        try:
            cls = get_model_class(str(model_type))
        except (KeyError, ValueError):
            return 2  # an unknown model_type is another check's finding
        return 1 if getattr(cls, "counts_complex_coils", False) is True else 2

    # Training strategies whose ``_forward_model`` UNCONDITIONALLY promotes the
    # image input to complex64 and real-stacks it ([B, C, H, W] complex →
    # [B, 2C, H, W] real) before the generator's nn.Conv2d. For a 1-channel
    # magnitude input (coil_processing_mode='rss_image' / 'magnitude' → 1
    # complex channel) this DOUBLES the model-visible channel count to 2, so
    # in_channels/out_channels must be 2, not 1. svd/flatten modes already
    # deliver real-stacked complex (2*N), so the round-trip is a no-op there —
    # the doubling below is guarded on ``expected_channels == 1`` to leave
    # those untouched. See virtual_fiducial_strategy._forward_model.
    #: Strategies that SYNTHESISE the model's input stack rather than passing
    #: the loaded batch through. For these, ``model.in_channels`` is decoupled
    #: from the coil pipeline entirely and the coil-channel arithmetic below
    #: describes the wrong quantity.
    _SYNTHESISED_STACK_STRATEGY_MARKERS: tuple[str, ...] = (
        "multi_acquisition_strategy",
        "ConcreteMultiAcquisitionStrategy",
    )
