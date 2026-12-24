"""Domain inference must read the leaves where the schema actually keeps them.

Three leaves the priority cascade consults moved when the ``data:`` block was
decomposed, and all three were still read flat:

==============================  ===============================================
legacy (what the code read)     canonical (where the value actually is)
==============================  ===============================================
``data.output_domain``          ``data.domain.output``
``data.normalize_kspace``       ``data.processing.enable_kspace_normalization``
``data.coil_processing_mode``   ``data.coils.processing_mode``
==============================  ===============================================

``_get_attr_safe(..., default)`` does not raise on a moved leaf -- it returns the
default. So on every real (Pydantic) config the P6 guard saw ``""`` / ``False``
and was **inert**, and an ``rss_image`` target (already an image) was reported as
needing an IFFT: the mirror-image regression ``_ensure_image_domain_target``
exists to prevent. Measured on ``exp_prcc_bloch_field`` before the fix::

    cfg.data.coils.processing_mode                   -> 'rss_image'
    _get_attr_safe(cfg.data, 'coil_processing_mode') -> ''
    needs_ifft_for_visualization(cfg)                -> (True, True)   # wrong

It hid because the unit tests stubbed ``data`` with a hand-rolled namespace
spelling the leaves FLAT -- the same spelling the code read. Test and code were
consistently wrong, so the suite was green. Driving the shared ``DataConfigStub``,
which puts the leaves where the schema does, is what exposed it.

P4 is the asymmetric one and needs its own cover: the retired flat spelling
defaulted to ``None`` while its canonical home defaults to ``'image'``, so a
naive repair would make P4 answer for *every* config and leave P5/P6/P7 dead.
Only ``model_fields_set`` separates a declaration from a default.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from spectramr.config.settings import TrainingSettings
from spectramr.data.dataset_type_domains import DATASET_TYPE_SIGNAL_DOMAINS
from spectramr.infrastructure.training.utils.domain_inference import (
    IMAGE_DATASET_TYPES,
    IMAGE_DOMAIN_COIL_MODES,
    infer_output_domain,
    loader_serves_kspace,
    loss_inverts_kspace_target,
    metric_transform_produced_image,
    needs_ifft_for_visualization,
    registered_output_domain,
    resolve_output_domain,
)
from tests.utils.corpus import tracked_yamls
from tests.utils.data_config_stub import DataConfigStub

EXPERIMENTS = Path(__file__).resolve().parents[5] / "experiments"

KSPACE_EMITTING_COIL_MODES = ("svd", "complex_sum")


def _config(**data_kwargs) -> SimpleNamespace:
    """A config whose ``data`` block has the real, decomposed shape.

    ``model`` and ``physics`` are ``None`` on purpose: a named model such as
    ``standard_unet`` sits in ``KNOWN_IMAGE_OUTPUT_MODELS`` and short-circuits
    the cascade at P3, leaving the data-side priorities under test unreached.
    """
    return SimpleNamespace(
        data=DataConfigStub(**data_kwargs),
        model=None,
        physics=None,
    )


@pytest.mark.unit
@pytest.mark.parametrize("coil_mode", sorted(IMAGE_DOMAIN_COIL_MODES))
def test_image_domain_coil_mode_overrides_kspace_dataset_type(coil_mode: str) -> None:
    """``dataset_type: kspace`` + an image-emitting coil mode is IMAGE domain.

    Both modes IFFT inside the dataset's TorchIO pipeline, so the target that
    reaches the visualiser is already an image. Reporting it as k-space is what
    produced the spectral / tiled-noise fakes. This is the assertion that was
    silently false: the mode lives under ``coils:`` and the reader looked for it
    flat, so it never matched.
    """
    config = _config(dataset_type="kspace", coil_processing_mode=coil_mode)

    assert config.data.coils.processing_mode == coil_mode, "stub must be canonical"
    assert infer_output_domain(config) == "image"
    assert needs_ifft_for_visualization(config) == (False, False)


@pytest.mark.unit
@pytest.mark.parametrize("coil_mode", KSPACE_EMITTING_COIL_MODES)
def test_kspace_dataset_without_an_image_coil_mode_stays_kspace(coil_mode: str) -> None:
    """The mirror case: a k-space-emitting mode must still be IFFT'd.

    Without it, "never IFFT" would satisfy the test above -- the failure mode
    the original guard was written against, inverted.
    """
    config = _config(dataset_type="kspace", coil_processing_mode=coil_mode)

    assert infer_output_domain(config) == "kspace"
    assert needs_ifft_for_visualization(config)[1] is True


@pytest.mark.unit
def test_kspace_normalization_marks_targets_as_kspace() -> None:
    """``processing.enable_kspace_normalization`` drives the k-space decision.

    Read flat as ``data.normalize_kspace`` it defaulted to ``False`` forever, so
    an unannotated-``dataset_type`` arm that normalises k-space was misclassified.
    """
    config = _config(dataset_type="npy_slice", normalize_kspace=True)

    assert config.data.processing.enable_kspace_normalization is True
    assert infer_output_domain(config) == "kspace"
    assert needs_ifft_for_visualization(config)[1] is True


@pytest.mark.unit
@pytest.mark.parametrize("dataset_type", sorted(IMAGE_DATASET_TYPES))
def test_an_image_dataset_never_serves_kspace(dataset_type: str) -> None:
    """Its k-space normalisation touches only k-space keys it never creates.

    15 inprogress arms (nifti_paired, image, oracle_bssfp, synthetic) normalised
    k-space and were reported as serving it, so their image targets were IFFT'd.
    """
    config = _config(dataset_type=dataset_type, normalize_kspace=True, output_domain="kspace")

    assert loader_serves_kspace(config) is False
    assert needs_ifft_for_visualization(config)[1] is False


@pytest.mark.unit
@pytest.mark.parametrize("dataset_type", ["kspace", "m4raw", "bart_kspace", "ismrmrd_kspace"])
def test_a_kspace_dataset_with_normalisation_still_serves_kspace(dataset_type: str) -> None:
    """The mirror case: the image-type guard must not swallow a real k-space loader."""
    assert loader_serves_kspace(_config(dataset_type=dataset_type, normalize_kspace=True))


@pytest.mark.unit
def test_image_dataset_types_are_derived_from_the_data_layer_table() -> None:
    """Every image-only row of the signal-domain table is covered; no k-space row is."""
    image_rows = {t for t, d in DATASET_TYPE_SIGNAL_DOMAINS.items() if "kspace" not in d}
    kspace_rows = set(DATASET_TYPE_SIGNAL_DOMAINS) - image_rows

    assert image_rows <= IMAGE_DATASET_TYPES
    assert not kspace_rows & IMAGE_DATASET_TYPES


@pytest.mark.unit
def test_undeclared_output_domain_does_not_short_circuit_the_cascade() -> None:
    """P4 must read a DECLARATION, not the schema default.

    ``data.domain.output`` defaults to ``'image'`` where the retired flat
    ``data.output_domain`` defaulted to ``None``. Reading it plainly would make
    P4 answer for every config and leave P5/P6/P7 dead -- so a silent arm whose
    ``dataset_type`` is k-space must still reach P6 and come back ``kspace``.
    """
    config = _config(dataset_type="kspace")

    assert "output" not in config.data.domain.model_fields_set
    assert config.data.domain.output == "image"  # the default P4 must ignore
    assert infer_output_domain(config) == "kspace"


@pytest.mark.unit
def test_a_real_arm_keeps_the_output_domain_its_yaml_declares() -> None:
    """Resolved through the real loader and fold, not a stand-in.

    ``_get_declared_path`` consults ``model_fields_set``, and every other test
    here drives ``DataConfigStub``, which sets fields via ``model_copy``. That
    proves nothing about the production path: if the RENAMES fold populated
    ``data.domain.output`` in a way that left ``model_fields_set`` empty, P4
    would ignore an explicit declaration and P6 would answer over the top of the
    user.

    Checks EVERY declaring arm, not the first. An earlier version returned after
    one and still claimed a corpus-wide result in this docstring — a measurement
    claim a single sample cannot support, which is the facade pattern this file
    exists to guard, one layer up. Both spellings count: the legacy
    ``data.output_domain`` (which folds) and the canonical
    ``data.domain.output``.
    """
    import yaml

    arms = tracked_yamls(EXPERIMENTS / "inprogress")
    if not arms:
        pytest.skip("no inprogress arms present")

    checked = 0
    for arm in arms:
        try:
            document = yaml.safe_load(arm.read_text())
        except Exception:  # a malformed arm is another test's problem
            continue
        if not isinstance(document, dict):
            continue
        data = document.get("data") or {}
        domain = data.get("domain")
        if "output_domain" in data:
            declared = data["output_domain"]
        elif isinstance(domain, dict) and "output" in domain:
            declared = domain["output"]
        else:
            continue

        settings = TrainingSettings.from_yaml(str(arm))
        assert "output" in settings.data.domain.model_fields_set, arm
        assert settings.data.domain.output == declared, arm
        checked += 1

    if not checked:
        pytest.skip("no arm declares an output domain")
    assert checked >= 50, (
        f"only {checked} arms declare an output domain — the corpus shrank far "
        "below the 72 measured on 2026-08-08; this test is going vacuous"
    )


@pytest.mark.unit
def test_a_flat_only_config_still_resolves() -> None:
    """Duck-typed stubs spelling the leaves flat keep working.

    The module is deliberately tolerant of non-Pydantic stand-ins, so the
    canonical-first read falls back rather than hard-failing. A real config never
    reaches this path -- the loader folds the legacy spelling into the block.
    """
    config = SimpleNamespace(
        data=SimpleNamespace(
            dataset_type="kspace",
            coil_processing_mode="rss_image",
        ),
        model=None,
        physics=None,
    )

    assert needs_ifft_for_visualization(config) == (False, False)


@pytest.mark.unit
def test_declared_kspace_output_is_kspace_without_normalisation() -> None:
    """The dataset obeys ``domain.output``, so the predicate must too.

    An m4raw arm with k-space normalisation off receives k-space; reading it as image
    left ``_ensure_image_domain_target`` a no-op on the kspace_filling baselines.
    """
    config = _config(dataset_type="m4raw", output_domain="kspace", normalize_kspace=False)

    assert loader_serves_kspace(config) is True
    assert needs_ifft_for_visualization(config)[1] is True


@pytest.mark.unit
def test_declared_kspace_output_still_yields_to_an_image_coil_mode() -> None:
    """``rss_image`` IFFTs inside the dataset, whatever ``domain.output`` says."""
    config = _config(
        dataset_type="m4raw", output_domain="kspace", coil_processing_mode="rss_image"
    )

    assert loader_serves_kspace(config) is False


@pytest.mark.unit
def test_defaulted_domain_output_does_not_count_as_kspace() -> None:
    """``domain.output`` defaults to ``'image'``; only a declaration may flip the answer."""
    config = _config(dataset_type="npy_slice", normalize_kspace=False)

    assert loader_serves_kspace(config) is False


@pytest.mark.unit
def test_m4raw_serves_kspace_with_normalisation_off() -> None:
    """The k-space dataset types come from the data layer, not a two-name literal."""
    assert loader_serves_kspace(_config(dataset_type="m4raw", normalize_kspace=False)) is True


@pytest.mark.unit
def test_absent_data_block_does_not_raise() -> None:
    """The helper is used on partially-built configs during the audit probe."""
    config = SimpleNamespace(data=None, model=None, physics=None)

    assert infer_output_domain(config) == "image"
    assert needs_ifft_for_visualization(config) == (False, False)


# ---------------------------------------------------------------------------
# metric_transform_produced_image (#927)
# ---------------------------------------------------------------------------
#
# ``_apply_metric_transforms`` has FOUR paths that return their input
# unchanged: ``metrics.domain == "none"``, ``validation.domain == "none"``, no
# ``transform_name`` resolvable anywhere, and a non-complex non-2-channel
# prediction with no configured transform. The diffusion validation path used to
# set ``is_preds_image = True`` unconditionally after calling it, so on a no-op
# the flag was a lie. Measured consequence on
# ``experiment_11_attention_none`` (cluster run 2026-08-08): the tensor came back
# ``(36, 8, 256, 256)`` float32 -- still k-space -- and every one of 135
# validation-image writes hit the ``kspace_to_image(already_image=True)`` guard
# and raised, so the run produced ZERO images while PSNR (computed on k-space)
# read 58 dB and ``robust_mri_psnr`` went NaN.
#
# The postcondition these pin: every metric transform in this codebase ends in a
# magnitude, so it changes the tensor's shape (coil collapse) or its dtype
# (complex -> real). Something that changes neither did not convert a domain.


@pytest.mark.unit
def test_a_noop_transform_returning_its_input_is_not_image_domain() -> None:
    """The exact #927 shape: 8-channel real k-space handed straight back."""
    kspace = torch.zeros(36, 8, 256, 256)

    assert metric_transform_produced_image(kspace, kspace) is False


@pytest.mark.unit
def test_an_unchanged_copy_is_not_image_domain() -> None:
    """A new object is not evidence of a conversion; shape+dtype must move."""
    kspace = torch.zeros(2, 8, 64, 64)

    assert metric_transform_produced_image(kspace, kspace.clone()) is False


@pytest.mark.unit
def test_a_coil_collapsing_transform_is_image_domain() -> None:
    """``ifft_magnitude`` / ``ifft_sense_adjoint`` RSS the coils away."""
    kspace = torch.zeros(2, 8, 64, 64)
    image = torch.zeros(2, 1, 64, 64)

    assert metric_transform_produced_image(kspace, image) is True


@pytest.mark.unit
def test_a_magnitude_transform_of_complex_is_image_domain() -> None:
    """``magnitude`` keeps the shape but drops complex -> real."""
    kspace = torch.zeros(2, 4, 64, 64, dtype=torch.complex64)
    image = torch.zeros(2, 4, 64, 64)

    assert metric_transform_produced_image(kspace, image) is True


@pytest.mark.unit
def test_per_coil_sense_adjoint_without_smaps_is_image_domain() -> None:
    """``sense_adjoint(smaps=None)`` skips the coil combine but still IFFTs.

    8 interleaved real channels pair into 4 complex coils, so the returned
    magnitude has 4 channels: the shape moved, and it IS image domain.
    """
    kspace = torch.zeros(2, 8, 64, 64)
    per_coil_image = torch.zeros(2, 4, 64, 64)

    assert metric_transform_produced_image(kspace, per_coil_image) is True


@pytest.mark.unit
def test_a_non_tensor_result_does_not_raise() -> None:
    """The helper runs inside validation; it must never be the thing that fails."""
    assert metric_transform_produced_image(None, None) is False
    assert metric_transform_produced_image(object(), object()) is True


class TestLoaderDomainIsNotAGeneratorTier:
    """``data.domain.output`` states the loader's output, not the generator's.

    It was tier 3 of the generator cascade and decided 0 of 1228 inprogress arms;
    it now feeds ``loader_serves_kspace`` only, so a registry-silent model in a
    legacy table keeps the table's answer whatever the loader declares.
    """

    @staticmethod
    def _cfg(model_type: str, declared: str):
        from types import SimpleNamespace

        return SimpleNamespace(
            model=SimpleNamespace(model_type=model_type, target_domain=None),
            data=SimpleNamespace(domain=SimpleNamespace(output=declared)),
            physics=None,
        )

    def test_declared_kspace_loader_leaves_the_image_legacy_set_deciding(self):
        from spectramr.infrastructure.training.utils.domain_inference import (
            KNOWN_IMAGE_OUTPUT_MODELS,
            registered_output_domain,
            resolve_output_domain,
        )

        legacy_image = sorted(KNOWN_IMAGE_OUTPUT_MODELS)[0]
        assert registered_output_domain(legacy_image) is None
        decision = resolve_output_domain(self._cfg(legacy_image, "kspace"))
        assert (decision.domain, decision.tier) == ("image", 4)
        assert not decision.declared

    def test_declared_image_loader_leaves_the_kspace_legacy_set_deciding(self):
        from spectramr.infrastructure.training.utils.domain_inference import (
            KNOWN_KSPACE_OUTPUT_MODELS,
            resolve_output_domain,
        )

        decision = resolve_output_domain(self._cfg(sorted(KNOWN_KSPACE_OUTPUT_MODELS)[0], "image"))
        assert (decision.domain, decision.tier) == ("kspace", 4)

    def test_the_legacy_set_still_answers_when_nothing_is_declared(self):
        """The reorder must not disable tier 4, only rank it."""
        from types import SimpleNamespace

        from spectramr.infrastructure.training.utils.domain_inference import (
            KNOWN_KSPACE_OUTPUT_MODELS,
            infer_output_domain,
        )

        legacy_kspace = sorted(KNOWN_KSPACE_OUTPUT_MODELS)[0]
        cfg = SimpleNamespace(
            model=SimpleNamespace(model_type=legacy_kspace, target_domain=None),
            data=SimpleNamespace(domain=SimpleNamespace(output=None)),
            physics=None,
        )
        assert infer_output_domain(cfg) == "kspace"

    def test_model_target_domain_still_outranks_both(self):
        """Tier 1 still outranks the legacy tables."""
        from types import SimpleNamespace

        from spectramr.infrastructure.training.utils.domain_inference import (
            KNOWN_KSPACE_OUTPUT_MODELS,
            infer_output_domain,
        )

        cfg = SimpleNamespace(
            model=SimpleNamespace(
                model_type=sorted(KNOWN_KSPACE_OUTPUT_MODELS)[0],
                target_domain="image",
            ),
            data=SimpleNamespace(domain=SimpleNamespace(output="kspace")),
            physics=None,
        )
        assert infer_output_domain(cfg) == "image"


class TestTheKspaceToImageBridgeHasAnOwner:
    """``needs_kspace_to_image_bridge`` answers "must the strategy apply A^H?".

    Until it existed the answer rode on ``use_dc``, so a k-space arm over a plain
    U-Net with no DC layer got raw k-space into its ``forward`` and rendered the
    DC-spike blob (``ei_unet_m4raw_r4``, cluster run 2026-09-20).
    """

    @staticmethod
    def _cfg(model_type: str, *, dataset_type: str = "kspace", coil_mode: str = "none"):
        from types import SimpleNamespace

        return SimpleNamespace(
            model=SimpleNamespace(model_type=model_type),
            data=SimpleNamespace(
                dataset_type=dataset_type,
                processing=SimpleNamespace(enable_kspace_normalization=True),
                coils=SimpleNamespace(processing_mode=coil_mode),
            ),
            physics=None,
        )

    def test_an_image_domain_model_over_a_kspace_loader_needs_it(self):
        from spectramr.infrastructure.training.utils.domain_inference import (
            needs_kspace_to_image_bridge,
        )
        from spectramr.models.init_registry import populate_model_registry

        populate_model_registry()
        assert needs_kspace_to_image_bridge(self._cfg("standard_unet")) is True

    def test_a_kspace_native_model_does_not(self):
        """``complex_unet`` declares ``input_domain='kspace'`` — the n2n backbone."""
        from spectramr.infrastructure.training.utils.domain_inference import (
            needs_kspace_to_image_bridge,
        )
        from spectramr.models.init_registry import populate_model_registry

        populate_model_registry()
        assert needs_kspace_to_image_bridge(self._cfg("complex_unet")) is False

    def test_an_unannotated_model_is_not_guessed_at(self):
        """443 of 593 registered models declare no ``input_domain``; "nobody said"
        must not resolve to "image"."""
        from spectramr.infrastructure.training.utils.domain_inference import (
            needs_kspace_to_image_bridge,
        )
        from spectramr.models.init_registry import populate_model_registry

        populate_model_registry()
        assert needs_kspace_to_image_bridge(self._cfg("varnet")) is False

    def test_an_image_domain_coil_mode_vetoes_it(self):
        """``rss_image`` IFFTs inside the dataset's TorchIO chain, so the batch is
        already an image even though ``dataset_type`` still reads kspace."""
        from spectramr.infrastructure.training.utils.domain_inference import (
            needs_kspace_to_image_bridge,
        )
        from spectramr.models.init_registry import populate_model_registry

        populate_model_registry()
        cfg = self._cfg("standard_unet", coil_mode="rss_image")
        assert needs_kspace_to_image_bridge(cfg) is False

    def test_loader_serves_kspace_is_the_one_owner_the_visualiser_also_reads(self):
        """Three call sites recomputed this predicate inline from the same four
        leaves. One owner, so they cannot drift (non-negotiable 17)."""
        from spectramr.infrastructure.training.utils.domain_inference import (
            loader_serves_kspace,
            needs_ifft_for_visualization,
        )

        for coil_mode in ("none", "rss_image"):
            cfg = self._cfg("standard_unet", coil_mode=coil_mode)
            assert needs_ifft_for_visualization(cfg)[1] is loader_serves_kspace(cfg)


@pytest.mark.unit
def test_a_loader_heuristic_is_not_reported_as_a_declaration() -> None:
    """P6 (the loader serves k-space) guesses; the infer output step must not raise on a guess."""
    decision = resolve_output_domain(_config(dataset_type="kspace", coil_processing_mode="svd"))

    assert (decision.domain, decision.tier, decision.declared) == ("kspace", 6, False)


@pytest.mark.unit
def test_a_target_domain_declaration_is_reported_as_one() -> None:
    config = SimpleNamespace(
        data=DataConfigStub(dataset_type="kspace"),
        model=SimpleNamespace(target_domain="kspace"),
        physics=None,
    )
    decision = resolve_output_domain(config)

    assert (decision.domain, decision.tier, decision.declared) == ("kspace", 1, True)
    assert infer_output_domain(config) == decision.domain


@pytest.mark.unit
@pytest.mark.parametrize("declared", ["complex", "k-space", ""])
def test_a_target_domain_naming_no_domain_refuses(declared: str) -> None:
    """Non-negotiable 3: the declaration refuses instead of falling to the registry or a guess."""
    from spectramr.domain.exceptions import ConfigurationError

    config = SimpleNamespace(
        data=DataConfigStub(dataset_type="kspace"),
        model=SimpleNamespace(model_type="kspace_cold_diffusion", target_domain=declared),
        physics=None,
    )
    with pytest.raises(ConfigurationError, match="is not an output domain"):
        resolve_output_domain(config)


@pytest.mark.unit
def test_a_loss_inverts_only_a_raw_kspace_target_the_loader_really_serves() -> None:
    """``rss_image`` already delivers an image, and other k-space types declare a chain."""
    assert loss_inverts_kspace_target(_config(dataset_type="kspace")) is True
    assert (
        loss_inverts_kspace_target(_config(dataset_type="kspace", coil_processing_mode="rss_image"))
        is False
    )
    assert loss_inverts_kspace_target(_config(dataset_type="m4raw", output_domain="kspace")) is False


@pytest.mark.parametrize(
    ("dataset_type", "coil_mode", "expected"),
    [
        ("nifti_paired", "none", True),
        ("oracle_bssfp", "none", True),  # complex images: still no k-space to invert
        ("kspace", "rss_image", True),
        ("m4raw", "none", False),
        ("synthetic", "none", False),  # unannotated: the data layer vouches for nothing
    ],
)
def test_an_image_only_loader_is_one_that_never_materialises_kspace(
    dataset_type: str, coil_mode: str, expected: bool
) -> None:
    from spectramr.infrastructure.training.utils.domain_inference import loader_serves_only_images

    config = SimpleNamespace(
        data=SimpleNamespace(
            dataset_type=dataset_type, coils=SimpleNamespace(processing_mode=coil_mode)
        )
    )
    assert loader_serves_only_images(config) is expected


#: Names sharing a MODEL_REGISTRY entry with a P4 set member but missing from that set:
#: the same class, a different legacy verdict. Shrink-only; a renamed arm must not move.
_KNOWN_P4_GAPS = frozenset(
    {
        ("image", "enhanced_deep_unet"),
        ("image", "enhanced_unet"),
        ("image", "d2_mamba"),
        ("kspace", "causal_transformer"),
    }
)


def _p4_gaps() -> set[tuple[str, str]]:
    from spectramr.infrastructure.training.utils import domain_inference as di
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    populate_model_registry()
    gaps = set()
    for domain, names in (
        ("image", di.KNOWN_IMAGE_OUTPUT_MODELS),
        ("kspace", di.KNOWN_KSPACE_OUTPUT_MODELS),
    ):
        for name in names & set(MODEL_REGISTRY):
            entry = MODEL_REGISTRY[name]
            gaps |= {(domain, k) for k, v in MODEL_REGISTRY.items() if v is entry} - {
                (domain, n) for n in names
            }
    return gaps


def test_every_spelling_of_a_p4_model_gets_the_same_legacy_verdict() -> None:
    """standard_unet and configurable_unet are one class; renaming an arm keeps its domain."""
    gaps = _p4_gaps()
    assert ("image", "configurable_unet") not in gaps
    assert gaps <= _KNOWN_P4_GAPS, f"new P4 gap(s): {sorted(gaps - _KNOWN_P4_GAPS)}"
    assert not _KNOWN_P4_GAPS - gaps, f"closed gap(s), drop them: {sorted(_KNOWN_P4_GAPS - gaps)}"


def test_a_registry_that_cannot_be_imported_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unimportable registry is refused, never read as "unregistered" (non-negotiable 3)."""
    monkeypatch.setitem(sys.modules, "spectramr.models.registry", None)
    with pytest.raises(ImportError, match=r"spectramr\.models\.registry"):
        registered_output_domain("unet")
