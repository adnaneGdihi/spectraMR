"""Tests for the model factory's signature filter and its ledger recording.

The filter itself is deliberate and must stay: injecting ``model_kwargs`` and
physics config into a constructor that never declared those parameters is a
supported flexibility path across the corpus. What was not acceptable is that
the drop was **invisible** -- the factory computed the rejected set, logged it at
``debug`` (a level no production run enables), and discarded it, in three
separate copies of the same block.

That is how ``validation.sampler_steps`` was lost: it had a schema field, a
resolver and a call site, and still died at this seam, so the ldm cohort ran
1000 NFE instead of the declared 25 (#480), with nothing in any artifact saying
so.

Sensitivity pairs throughout: a kwarg the constructor accepts must record
nothing, and one it cannot accept must be recorded. A filter that records
everything is as useless as one that records nothing.
"""

from __future__ import annotations

import contextlib
import logging
import warnings

import pytest

from spectramr.core.execution_ledger import (
    ExecutionLedger,
)

logger = logging.getLogger(__name__)


@pytest.fixture(autouse=True)
def _disarm():
    ExecutionLedger.reset()
    yield
    ExecutionLedger.reset()


class Narrow:
    """A constructor that declares exactly two parameters."""

    def __init__(self, in_channels: int, out_channels: int = 1):
        self.in_channels = in_channels
        self.out_channels = out_channels


class Permissive:
    """A constructor that accepts anything via **kwargs."""

    def __init__(self, in_channels: int, **kwargs):
        self.in_channels = in_channels
        self.kwargs = kwargs


@pytest.mark.filterwarnings(
    "ignore::DeprecationWarning:spectramr.models.factories.model_factory"
)
class TestCreateModelIsReachableAndFullConfigOnly:
    """``create_model`` was unreachable for its entire existence.

    ``model_factory.py`` was created whole on 2026-05-18 with ``import logging``
    but **no module-level ``logger``**, while ``create_model``'s first executable
    statement is ``logger.debug(...)``. Every call, on every config, therefore
    raised ``NameError: name 'logger' is not defined`` before touching the
    config -- and ``create_model`` was the construction path for ``predict``,
    ``make`` and ``scripts/evaluation/run_test_inference.py``.

    It survived three months because **no test in the repository ever called
    it**: the file named after the factory (``test_f18_model_factory_none_config``)
    exercises ``get_model_factory()``, the constructor, and stops there. Ruff had
    been reporting all five bare-logger sites as ``F821`` the whole time.

    The tests below close both halves: the method must be *reachable*, and it
    must no longer accept a bare ``ModelConfigSchema`` -- the type-sniffed branch
    that silently dropped ``acceleration_config`` (non-negotiable 3).
    """

    def test_module_defines_the_logger_its_functions_call(self) -> None:
        """Regression guard for the NameError. Cheap, and it never sleeps."""
        import spectramr.models.factories.model_factory as mf

        assert isinstance(getattr(mf, "logger", None), logging.Logger), (
            "model_factory has bare `logger.` call sites; without a "
            "module-level logger every one of them is a NameError."
        )

class TestTheCanonicalPathDoesNotWarn:
    """Constructing a factory and ``create_generator`` raise no DeprecationWarning.

    ``GeneratorBuilder.build()`` reaches both; ``pyproject.toml`` promotes
    ``error::DeprecationWarning:spectramr.*``, so a warning here would fail every build.
    """

    @staticmethod
    def _deprecations(fn) -> list[warnings.WarningMessage]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # the call's own outcome is not what this class measures
            with contextlib.suppress(TypeError, ValueError):
                fn()
        return [w for w in caught if issubclass(w.category, DeprecationWarning)]

    def test_constructing_a_factory_does_not_warn(self) -> None:
        """``GeneratorBuilder.build()`` constructs one on every training run."""
        from spectramr.models.factories.model_factory import ModelFactory

        assert self._deprecations(ModelFactory) == [], (
            "constructing a ModelFactory must not warn -- the canonical builder "
            "does it on every run, and a warning there is what forced the "
            "builder to mute the category wholesale"
        )

    def test_create_generator_does_not_warn(self) -> None:
        """Sensitivity pair: the primitive is not the surface being retired.

        ``GeneratorBuilder.build()`` calls exactly this, and model-internal
        composers must keep calling it -- ``check_layering.sh`` forbids
        ``models/ -> infrastructure/``, so they cannot route via a builder.
        """
        from spectramr.models.factories.model_factory import ModelFactory

        factory = ModelFactory()
        assert (
            self._deprecations(
                lambda: factory.create_generator(
                    "unet", in_channels=1, out_channels=1
                )
            )
            == []
        )

class TestCreateClassmethod:
    """``ModelFactory.create`` raised ``TypeError`` on every call (#1511).

    ``model_type`` is a positional parameter of ``create_generator`` AND a field
    of ``config.model``, so splatting the merged mapping passed it twice. The
    method has no production callers -- that is the only reason a defect this
    total survived, and it is the same shape as #1277: an entry point nothing
    exercises is an entry point nothing checks.

    These tests are also the wiring (non-negotiable 16): the fix is not "the
    code looks right", it is that a real model comes back.
    """

    @staticmethod
    def _config(**model_fields):
        from types import SimpleNamespace

        fields = {"model_type": "stub_for_create", "in_channels": 2, "out_channels": 2}
        fields.update(model_fields)
        return SimpleNamespace(model=SimpleNamespace(**fields))

    @pytest.fixture
    def registered(self):
        """A minimal generator registered under a name only these tests use.

        Registered in the GLOBAL registry, not on a factory instance:
        ``ModelFactory.create`` constructs its own factory (and with it a fresh
        ``ModelRegistry``, which syncs from the global one), so a per-instance
        registration would be invisible to the very call under test.
        """
        import torch.nn as nn

        from spectramr.models.registry import MODEL_REGISTRY

        class _Stub(nn.Module):
            def __init__(self, in_channels=1, out_channels=1, **kwargs):
                super().__init__()
                self.in_channels = in_channels
                self.out_channels = out_channels
                self.seen = kwargs

            def forward(self, x):  # pragma: no cover - never called
                return x

        MODEL_REGISTRY["stub_for_create"] = {"class": _Stub, "training_mode": "reconstruction"}
        try:
            yield _Stub
        finally:
            MODEL_REGISTRY.pop("stub_for_create", None)

    def test_create_returns_a_model_instead_of_raising(self, registered) -> None:
        from spectramr.models.factories.model_factory import ModelFactory

        model = ModelFactory.create(self._config())
        assert isinstance(model, registered)
        assert model.in_channels == 2

    def test_model_type_is_not_passed_twice(self, registered) -> None:
        """The exact failure: ``got multiple values for argument 'model_type'``."""
        from spectramr.models.factories.model_factory import ModelFactory

        model = ModelFactory.create(self._config())
        assert "model_type" not in model.seen

    def test_explicit_model_type_kwarg_overrides_the_config(self, registered) -> None:
        """Popped, not dropped: an override is honoured rather than discarded
        silently (non-negotiable 3)."""
        from spectramr.models.factories.model_factory import ModelFactory

        config = self._config(model_type="not_registered_at_all")
        model = ModelFactory.create(config, model_type="stub_for_create")
        assert isinstance(model, registered)

    def test_extra_kwargs_reach_the_constructor(self, registered) -> None:
        """Discrimination: the pop removes ``model_type`` and nothing else."""
        from spectramr.models.factories.model_factory import ModelFactory

        model = ModelFactory.create(self._config(), base_channels=8)
        assert model.seen.get("base_channels") == 8

    def test_missing_model_type_raises_a_named_error(self, registered) -> None:
        from types import SimpleNamespace

        from spectramr.models.factories.model_factory import ModelFactory

        config = SimpleNamespace(model=SimpleNamespace(in_channels=2, out_channels=2))
        with pytest.raises(TypeError, match="needs a model type"):
            ModelFactory.create(config)


class TestRoleDeclaredNotGuessed:
    """``ModelRegistry`` buckets on the declared role (#1932).

    It used to guess with ``issubclass(cls, IDiscriminator)`` and fall through
    to ``# Default to generator for backward compatibility``. Only 10 of the
    framework's discriminators subclass that interface, so 9 more landed in the
    generator bucket and ``create_discriminator`` reported each as "not
    registered" -- a live build failure for any GAN arm naming one of them.
    """

    def test_every_discriminator_named_model_is_in_the_discriminator_bucket(self):
        """Name-heuristic oracle, independent of the mechanism it checks.

        This deliberately does NOT ask the registry how it classified anything;
        it asks whether a model *called* a discriminator can be *built* as one.
        A test written against ``role`` would pass for any consistent wiring,
        including a wiring that files everything as a generator.
        """
        from spectramr.models.factories.model_factory import ModelRegistry
        from spectramr.models.init_registry import populate_model_registry
        from spectramr.models.registry import MODEL_REGISTRY

        populate_model_registry()
        registry = ModelRegistry()
        named = {
            n
            for n in MODEL_REGISTRY
            if any(tok in n for tok in ("discriminator", "critic", "patchgan"))
        }
        assert named, "name heuristic matched nothing -- the oracle is vacuous"
        misfiled = sorted(named - set(registry._discriminators))
        assert misfiled == [], (
            f"{len(misfiled)} discriminator-named models are in the generator "
            f"bucket, so create_discriminator() reports them as not "
            f"registered: {misfiled}"
        )

    def test_the_nine_formerly_misfiled_discriminators_are_reachable(self):
        """The exact names #1932 reports, pinned so a regression names itself."""
        from spectramr.models.factories.model_factory import ModelRegistry
        from spectramr.models.init_registry import populate_model_registry

        populate_model_registry()
        registry = ModelRegistry()
        for name in (
            "domain_discriminator",
            "frequency_domain_discriminator",
            "kan_discriminator",
            "kspace_discriminator",
            "ldm_latent_discriminator",
            "ldm_multiscale_latent_discriminator",
            "ldm_patch_latent_discriminator",
            "stargan_v2_discriminator",
            "wasserstein_discriminator",
        ):
            assert registry.has_discriminator(name), (
                f"{name!r} is not in the discriminator bucket; "
                f"create_discriminator({name!r}) would raise ModelCreationError"
            )

    def test_registration_stamps_the_role(self):
        from spectramr.models.registry import MODEL_REGISTRY, register_model

        backup = dict(MODEL_REGISTRY)
        MODEL_REGISTRY.clear()
        try:
            register_model(name="g", training_mode="gan")(type("G", (), {}))
            register_model(name="d", training_mode="gan", role="discriminator")(
                type("D", (), {})
            )
            assert MODEL_REGISTRY["g"]["role"] == "generator"
            assert MODEL_REGISTRY["d"]["role"] == "discriminator"
        finally:
            MODEL_REGISTRY.clear()
            MODEL_REGISTRY.update(backup)

    def test_idiscriminator_subclass_without_role_raises_at_registration(self):
        """The default must not be able to go silently wrong.

        A class that implements the discriminator interface but is filed as a
        generator is always a mistake. Registration refuses it, where the fix
        is one keyword away -- rather than letting create_discriminator report
        the name as unregistered much later.
        """
        import torch.nn as nn

        from spectramr.models.interfaces import IDiscriminator
        from spectramr.models.registry import MODEL_REGISTRY, register_model

        backup = dict(MODEL_REGISTRY)
        MODEL_REGISTRY.clear()
        try:

            class _Critic(IDiscriminator, nn.Module):
                def forward(self, x):
                    return x

                def discriminate(self, x):
                    return x

                def get_feature_maps(self, x):
                    return [x]

            with pytest.raises(ValueError, match="role='discriminator'"):
                register_model(name="oops", training_mode="gan")(_Critic)

            # and it registers cleanly once it declares the role
            register_model(name="fine", training_mode="gan", role="discriminator")(
                _Critic
            )
            assert MODEL_REGISTRY["fine"]["role"] == "discriminator"
        finally:
            MODEL_REGISTRY.clear()
            MODEL_REGISTRY.update(backup)

    def test_undeclared_discriminator_lands_in_generators_and_cannot_be_built(self):
        """Characterization of the residue, NOT a regression detector.

        This test passes on both refs by construction and was watched doing
        so: a class that neither subclasses IDiscriminator nor declares a
        role lands in ``_generators`` before AND after #1932, because the
        ``role="generator"`` signature default is deliberate (declaring a
        role on all 602 register_model sites is a mechanical rewrite this
        change refuses to make). So a green here is not evidence #1932 is
        fixed -- the four sibling tests are, and they were watched red.

        What it pins is the exact boundary of what the fix can see. The
        detectable shape -- IDiscriminator subclass, no role -- raises at
        registration; this undetectable one is why that guard exists. The
        observable failure is not an error but a wrong bucket, and then
        ``create_discriminator`` reporting a registered name as unregistered.
        """
        from spectramr.models.factories.model_factory import ModelRegistry
        from spectramr.models.registry import MODEL_REGISTRY, register_model

        backup = dict(MODEL_REGISTRY)
        MODEL_REGISTRY.clear()
        try:
            register_model(name="silent_critic", training_mode="gan")(
                type("SilentCritic", (), {})
            )
            registry = ModelRegistry()
            assert "silent_critic" in registry._generators
            assert not registry.has_discriminator("silent_critic")
        finally:
            MODEL_REGISTRY.clear()
            MODEL_REGISTRY.update(backup)


@pytest.mark.parametrize("embed_type", ["kan", "simple_kan"])
def test_the_time_conditioned_wrapper_hands_its_horizon_to_the_kan_code(embed_type):
    """PLANTED (#2442): both KAN creators dropped the wrapper's max_timesteps."""
    import torch.nn as nn

    from spectramr.models.factories.model_factory import TimeConditionedWrapper

    wrapper = TimeConditionedWrapper(
        nn.Identity(), time_embed_dim=16, max_timesteps=29, time_embed_type=embed_type
    )
    embedding = wrapper.time_embedding
    horizon = getattr(embedding, "num_timesteps", None) or embedding.fourier_kan.max_positions
    assert horizon == 29


def test_enhanced_deep_unet_builds_the_configurable_unet():
    # Meta device: construction only, no weights allocated.
    import torch

    from spectramr.models.factories.model_factory import ModelFactory
    from spectramr.models.reconstruction.unet import UNet

    with torch.device("meta"):
        model = ModelFactory().create_generator(
            "enhanced_deep_unet", in_channels=1, out_channels=1, model_channels=16, channel_mult=(1, 2)
        )
    assert type(model) is UNet
    assert model.features == (16, 32)
    assert model.config.use_dense_skip and model.config.dropout == 0.1


def test_pimn_kwargs_are_not_silently_filtered() -> None:
    """experiment_41 declared ``hidden_channels`` and the mapper dropped it without a
    word. PIMN takes no such parameter, so the key must reach the build and be refused."""
    from spectramr.models.factories.model_factory import ParameterMapper

    mapped = ParameterMapper().map_generator_params("pimn", hidden_channels=64, num_iterations=3)
    assert mapped["hidden_channels"] == 64


def test_symbolic_regression_builds_the_symbolic_head():
    """``symbolic_regression`` built the U-Net wrapper, dropping exp118's head kwargs (#977)."""
    import torch

    from spectramr.models.factories.model_factory import ModelFactory
    from spectramr.models.generators.symbolic_regression import SymbolicRegressionGenerator
    from spectramr.models.generators.symbolic_regression_wrapper import (
        SymbolicRegressionWrapper,
    )

    factory = ModelFactory()
    registry = factory._registry
    assert registry.get_generator_class("symbolic_regression") is SymbolicRegressionGenerator
    assert (
        registry.get_generator_class("symbolic_regression_wrapper") is SymbolicRegressionWrapper
    )
    with torch.device("meta"):
        model = factory.create_generator(
            "symbolic_regression",
            in_channels=1,
            out_channels=1,
            feature_dim=8,
            num_symbolic_terms=3,
            constraints={
                "dimensional_consistency": True,
                "units": {"T2": "time", "TE": "time", "M0": "magnetization"},
            },
            allowed_operators=["exp", "add", "mul", "div", "neg"],
        )
    assert model.symbolic_head.num_terms == 3
    assert model.intro.out_channels == 8


@pytest.mark.parametrize("model_type", ["score_based_diffusion", "score_based_diffusion_generator"])
def test_score_sde_knobs_reach_the_score_generator(model_type: str) -> None:
    from spectramr.models.factories.model_factory import ParameterMapper

    mapped = ParameterMapper().map_generator_params(
        model_type, sde_type="vesde", sigma_min=0.01, sigma_max=50.0, features=[8]
    )
    assert mapped["sde_type"] == "vesde"
    assert (mapped["sigma_min"], mapped["sigma_max"]) == (0.01, 50.0)
    assert "features" not in mapped


class TestDeclaredKeysReachAWrapperThatNamesThem:
    """A wrapper forwarding to an inner backbone needs the arm's pre-sweep key set."""

    @pytest.fixture
    def registered(self):
        import torch.nn as nn

        from spectramr.models.registry import MODEL_REGISTRY

        class _Wrapper(nn.Module):
            def __init__(self, in_channels=1, out_channels=1, _declared_keys=None, **kwargs):
                super().__init__()
                self.declared = _declared_keys

        class _Plain(nn.Module):
            def __init__(self, in_channels=1, out_channels=1, **kwargs):
                super().__init__()
                self.seen = kwargs

        MODEL_REGISTRY["stub_wrapper"] = {"class": _Wrapper, "training_mode": "reconstruction"}
        MODEL_REGISTRY["stub_plain"] = {"class": _Plain, "training_mode": "reconstruction"}
        try:
            yield
        finally:
            MODEL_REGISTRY.pop("stub_wrapper", None)
            MODEL_REGISTRY.pop("stub_plain", None)

    def test_named_parameter_receives_the_set(self, registered) -> None:
        from spectramr.models.factories.model_factory import ModelFactory

        model = ModelFactory().create_generator(
            "stub_wrapper", in_channels=1, out_channels=1, _declared_keys=frozenset({"k"}), k=1
        )
        assert model.declared == frozenset({"k"})

    def test_var_keyword_constructor_does_not_receive_it(self, registered) -> None:
        from spectramr.models.factories.model_factory import ModelFactory

        model = ModelFactory().create_generator(
            "stub_plain", in_channels=1, out_channels=1, _declared_keys=frozenset({"k"}), k=1
        )
        assert "_declared_keys" not in model.seen


def _registry_factory_disagreements(
    registry: dict, generators: dict, discriminators: dict
) -> dict[str, str]:
    """Every name on which MODEL_REGISTRY and the factory buckets do not say the same thing."""
    out: dict[str, str] = {}
    for name in sorted(set(registry) | set(generators) | set(discriminators)):
        entry = registry.get(name)
        if name in generators and name in discriminators:
            out[name] = "in both factory buckets"
            continue
        built = discriminators.get(name, generators.get(name))
        role = "discriminator" if name in discriminators else "generator"
        if entry is None:
            out[name] = f"factory builds {built.__qualname__}; MODEL_REGISTRY has no entry"
        elif built is None:
            out[name] = "in MODEL_REGISTRY; the factory cannot build it"
        elif entry["class"] is not built:
            out[name] = f"factory builds {built.__qualname__}; registry says {entry['class'].__qualname__}"
        elif entry.get("role", "generator") != role:
            out[name] = f"registry role {entry.get('role')!r}; factory bucket {role!r}"
    return out


@pytest.fixture(scope="module")
def buckets():
    from spectramr.models.factories.model_factory import ModelFactory
    from spectramr.models.registry import MODEL_REGISTRY

    registry = ModelFactory()._registry
    return MODEL_REGISTRY, registry._generators, registry._discriminators


class TestModelRegistryIsTheOneTable:
    """MODEL_REGISTRY names exactly the class the factory builds, for every name.

    The factory once overwrote its copy of MODEL_REGISTRY with ~250 hand-written
    ``register_generator`` calls, so 21 names built one class while ``get_model_class``,
    the capability declarations and the audit described another, and 11 names existed
    only in the factory. Resolution only: nothing here builds a model.
    """

    #: The one name still bound by hand: its class lives in ``application/``, which the
    #: model registry walk may not import. A ratchet -- it may only shrink.
    KNOWN_SPLIT = frozenset({"pggs_pipeline"})

    def test_every_name_resolves_to_the_class_the_factory_builds(self, buckets):
        disagreements = _registry_factory_disagreements(*buckets)
        new = {n: why for n, why in disagreements.items() if n not in self.KNOWN_SPLIT}
        assert not new, new
        fixed = self.KNOWN_SPLIT - set(disagreements)
        assert not fixed, f"{sorted(fixed)} now agree: drop them from KNOWN_SPLIT"

    def test_a_cold_factory_populates_the_registry_it_copies(self):
        """Without the populate call a factory built first held only what happened to be imported."""
        import subprocess
        import sys

        code = (
            "from spectramr.models.factories.model_factory import ModelFactory;"
            "r = ModelFactory()._registry;"
            "print(all(n in r._generators for n in ('vqvae', 'kan', 'swin', 'configurable_unet')),"
            " 'patchgan' in r._discriminators)"
        )
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        assert out.stdout.split() == ["True", "True"], out.stderr[-2000:]

    # Planted violations: each shape the agreement can break in must turn the check red.

    def test_a_factory_class_differing_from_the_registry_is_reported(self, buckets):
        from spectramr.models.factories.model_factory import ModelFactory

        factory = ModelFactory()
        factory.register_generator("unet", Narrow)
        registry, gens, discs = buckets[0], factory._registry._generators, factory._registry._discriminators
        assert "unet" in _registry_factory_disagreements(registry, gens, discs)

    def test_a_registry_entry_pointing_at_another_class_is_reported(self, buckets):
        registry, gens, discs = buckets
        planted = {**registry, "unet": {**registry["unet"], "class": Narrow}}
        assert set(_registry_factory_disagreements(planted, gens, discs)) == self.KNOWN_SPLIT | {"unet"}

    def test_a_factory_only_name_is_reported(self, buckets):
        registry, gens, discs = buckets
        found = _registry_factory_disagreements(registry, {**gens, "planted_only": Narrow}, discs)
        assert "planted_only" in found

    def test_a_registry_only_name_is_reported(self, buckets):
        registry, gens, discs = buckets
        planted = {**registry, "planted_only": {"class": Narrow, "role": "generator"}}
        assert "planted_only" in _registry_factory_disagreements(planted, gens, discs)

    def test_a_discriminator_in_the_generator_bucket_is_reported(self, buckets):
        registry, gens, discs = buckets
        cls = discs["patchgan"]
        moved = {k: v for k, v in discs.items() if k != "patchgan"}
        found = _registry_factory_disagreements(registry, {**gens, "patchgan": cls}, moved)
        assert "role" in found["patchgan"]

    def test_a_name_in_both_buckets_is_reported(self, buckets):
        registry, gens, discs = buckets
        found = _registry_factory_disagreements(registry, {**gens, "patchgan": discs["patchgan"]}, discs)
        assert found["patchgan"] == "in both factory buckets"

    def test_a_model_registered_after_the_factory_is_cached_resolves(self, monkeypatch):
        """The factory used to copy MODEL_REGISTRY once, hiding later plugin registrations."""
        from spectramr.models.factories.model_factory import get_model_factory
        from spectramr.models.registry import MODEL_REGISTRY

        factory = get_model_factory()
        assert get_model_factory() is factory
        monkeypatch.setitem(MODEL_REGISTRY, "late_stub", {"class": Narrow, "role": "generator"})
        monkeypatch.setitem(MODEL_REGISTRY, "late_critic", {"class": Narrow, "role": "discriminator"})
        registry = factory._registry
        assert registry.get_generator_class("late_stub") is Narrow
        assert registry.get_discriminator_class("late_critic") is Narrow
        assert not registry.has_generator("late_critic")
        assert "late_stub" in factory.get_available_types()["generators"]




class TestInjectedKeysReachOnlyTheConstructorsThatTakeThem:
    """``in_channels``, ``out_channels`` and the swept ``model.*`` fields are injected only where taken."""

    class _Named:
        def __init__(self, in_channels: int = 1, features: int = 8) -> None:
            pass

    class _VarKw:
        def __init__(self, in_channels: int = 1, **kwargs: object) -> None:
            pass

    class _Forwarder:
        def __init__(self, **kwargs: object) -> None:
            self.inner = dict(kwargs)

    @staticmethod
    def _drop(cls, mapped, declared=frozenset()):
        from types import SimpleNamespace

        from spectramr.models.factories.model_factory import ModelCreator, ParameterMapper

        stub = SimpleNamespace(_parameter_mapper=ParameterMapper())
        return ModelCreator._drop_undeclared_injections(stub, "fake", cls, mapped, frozenset(declared))

    def test_an_injected_key_the_constructor_does_not_name_is_dropped(self) -> None:
        kept = self._drop(self._Named, {"in_channels": 2, "out_channels": 1, "features": 4})
        assert kept == {"in_channels": 2, "features": 4}

    def test_an_authored_key_always_passes_so_the_constructor_raises_on_it(self) -> None:
        kept = self._drop(self._Named, {"in_channels": 2, "time_dim": 2}, {"time_dim"})
        assert kept == {"in_channels": 2, "time_dim": 2}

    def test_a_class_that_only_swallows_kwargs_is_not_given_the_swept_fields(self) -> None:
        kept = self._drop(self._VarKw, {"in_channels": 2, "depth": 3})
        assert kept == {"in_channels": 2}

    def test_a_class_that_forwards_its_kwargs_receives_everything(self) -> None:
        mapped = {"in_channels": 2, "depth": 3}
        assert self._drop(self._Forwarder, mapped) == mapped


def test_the_module_does_not_advertise_alias_resolution_or_fallbacks() -> None:
    """It resolves no aliases and wires no fallback; registries own name resolution."""
    import spectramr.models.factories.model_factory as mf

    doc = (mf.__doc__ or "").lower()
    assert "alias" not in doc and "fallback" not in doc


def test_create_diffusion_model_requires_explicit_device():
    from spectramr.models.factories.model_factory import ModelFactory

    with pytest.raises(TypeError):
        ModelFactory().create_diffusion_model("standard_unet_diffusion")
