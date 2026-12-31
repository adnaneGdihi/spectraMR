"""The inference family comes from the training strategy class, for every loadable arm."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from spectramr.config.settings import TrainingSettings
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.inference import inference_factory
from spectramr.infrastructure.inference.inference_factory import (
    SINGLE_FORWARD_FAMILIES,
    InferenceStrategyFactory,
    required_forward_arguments,
    resolve_inference_family,
)
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
from tests.utils.corpus import tracked_yamls

_ROOT = Path(__file__).resolve().parents[4]
_STRATEGIES = "spectramr.infrastructure.training.strategies."


def _corpus() -> list[Path]:
    return sorted(
        p
        for tree in ("active", "inprogress")
        for p in tracked_yamls(_ROOT / "experiments" / tree)
    )


def _cfg(
    strategy_class: str,
    *,
    model_type: str = "unet",
    diffusion: object = None,
    **training: object,
) -> object:
    return SimpleNamespace(
        training=SimpleNamespace(
            strategy_class=_STRATEGIES + strategy_class, diffusion=diffusion, **training
        ),
        model=SimpleNamespace(model_type=model_type),
        # The dump every real config carries: declared, unset blocks included.
        model_dump=lambda: {"diffusion": None, "gan": None, "vae": None},
    )


def test_a_reconstruction_arm_with_an_unset_diffusion_block_is_reconstruction() -> None:
    """The defect: key presence in the dump routed plain reconstruction arms to the DDIM loop."""
    cfg = _cfg("reconstruction.ReconstructionTrainingStrategy")
    assert resolve_inference_family(cfg) == "reconstruction"


def test_a_diffusion_arm_is_diffusion_and_a_cold_one_is_cold() -> None:
    assert resolve_inference_family(_cfg("diffusion.DiffusionTrainingStrategy")) == "diffusion"
    cold = _cfg(
        "diffusion.DiffusionTrainingStrategy", diffusion=SimpleNamespace(type="cold", sampler=None)
    )
    assert resolve_inference_family(cold) == "cold_diffusion"
    by_model = _cfg("diffusion.DiffusionTrainingStrategy", model_type="kspace_cold_diffusion")
    assert resolve_inference_family(by_model) == "cold_diffusion"


def test_a_cold_generator_under_a_gan_strategy_stays_a_gan() -> None:
    """The architecture is not the paradigm."""
    cfg = _cfg("gan.GANTrainingStrategy", model_type="kspace_cold_diffusion_generator")
    assert resolve_inference_family(cfg) == "gan"


def test_a_refused_strategy_names_what_its_validation_forward_needs() -> None:
    cfg = _cfg("stargan_v2_strategy.StarGANv2TrainingStrategy")
    with pytest.raises(ConfigurationError, match=r"StarGANv2TrainingStrategy.*style code"):
        resolve_inference_family(cfg)


def test_a_strategy_with_neither_family_nor_reason_is_refused_generically(monkeypatch) -> None:
    class _Undeclared(BaseTrainingStrategy):
        pass

    monkeypatch.setattr(
        TrainingStrategyFactory, "get_strategy_class", lambda self, config: _Undeclared
    )
    with pytest.raises(ConfigurationError, match=r"_Undeclared.*declares no inference family"):
        resolve_inference_family(_cfg("reconstruction.ReconstructionTrainingStrategy"))


def test_a_subclass_inherits_the_reason_of_the_strategy_it_extends() -> None:
    """IB-VF simulates its input exactly as the virtual-fiducial strategy it subclasses."""
    cfg = _cfg("ib_vf_strategy.IBVFTrainingStrategy")
    with pytest.raises(ConfigurationError, match="simulates its model input"):
        resolve_inference_family(cfg)


class _OneInput:
    def forward(self, x, timesteps=None, *, cond=None, **kwargs):
        return x


class _NeedsField:
    def forward(self, x, *, field_strength):
        return x


class _NeedsStyle:
    def forward(self, x, s):
        return x


class _NoInput:
    def forward(self, *, scanner_id):
        return scanner_id


def test_required_forward_arguments_lists_what_a_single_input_call_leaves_unset() -> None:
    assert required_forward_arguments(_OneInput) == ()
    assert required_forward_arguments(_NeedsField) == ("field_strength",)
    assert required_forward_arguments(_NeedsStyle) == ("s",)
    assert required_forward_arguments(_NoInput) == ("<an input tensor>", "scanner_id")


def test_a_single_forward_family_over_a_generator_that_needs_more_is_refused(monkeypatch) -> None:
    """Planted: a reconstruction strategy whose registered generator requires a style."""
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    populate_model_registry()
    monkeypatch.setitem(MODEL_REGISTRY, "planted_needs_style", {"class": _NeedsStyle})
    cfg = _cfg("reconstruction.ReconstructionTrainingStrategy", model_type="planted_needs_style")
    with pytest.raises(ConfigurationError, match=r"_NeedsStyle\.forward also requires \['s'\]"):
        resolve_inference_family(cfg)


def test_a_planted_family_its_generator_cannot_satisfy_is_refused(monkeypatch) -> None:
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    class _Declares(BaseTrainingStrategy):
        inference_family = "reconstruction"

    populate_model_registry()
    monkeypatch.setitem(MODEL_REGISTRY, "planted_needs_field", {"class": _NeedsField})
    monkeypatch.setattr(
        TrainingStrategyFactory, "get_strategy_class", lambda self, config: _Declares
    )
    cfg = _cfg("reconstruction.ReconstructionTrainingStrategy", model_type="planted_needs_field")
    with pytest.raises(ConfigurationError, match=r"_Declares.*also requires \['field_strength'\]"):
        resolve_inference_family(cfg)
    monkeypatch.setitem(MODEL_REGISTRY, "planted_needs_field", {"class": _OneInput})
    assert resolve_inference_family(cfg) == "reconstruction"


def test_disentangled_vae_resolves_by_generator_and_refuses_a_second_strategy() -> None:
    name = "disentangled_vae_strategy.DisentangledVAETrainingStrategy"
    # training_mode "vae" names VAETrainingStrategy: two strategies declared, so the arm refuses.
    with pytest.raises(ConfigurationError, match="declares two strategies"):
        resolve_inference_family(_cfg(name, training_mode="vae"))
    by_model = _cfg(name, training_mode=None, model_type="disentangled_generator")
    assert resolve_inference_family(by_model) == "disentangled"


@pytest.mark.parametrize(
    ("family", "model_type", "expected"),
    [
        (None, "disentangled_mri", "disentangled"),  # unset: the model_type rule
        (None, "unet", "vae"),
        ("vae", "disentangled_mri", "vae"),
        ("disentangled", "unet", "disentangled"),
    ],
)
def test_disentangled_vae_declared_family_beats_the_generator_name(
    family, model_type, expected
) -> None:
    name = "disentangled_vae_strategy.DisentangledVAETrainingStrategy"
    block = SimpleNamespace(inference_family=family)
    cfg = _cfg(name, training_mode=None, model_type=model_type, disentangled_vae=block)
    assert resolve_inference_family(cfg) == expected


def test_cyclegan_is_reconstruction_unless_its_generator_is_b0_conditioned() -> None:
    plain = _cfg("cyclegan_strategy.CycleGANTrainingStrategy", model_type="cyclegan_generator")
    assert resolve_inference_family(plain) == "reconstruction"
    conditioned = _cfg(
        "cyclegan_strategy.CycleGANTrainingStrategy", model_type="b0_hypernetwork_generator"
    )
    with pytest.raises(ConfigurationError, match="output-domain field strength"):
        resolve_inference_family(conditioned)


def test_privileged_learning_serves_the_student_and_refuses_the_teacher() -> None:
    name = "privileged_learning_strategy.PrivilegedLearningStrategy"
    student = _cfg(name, privileged=SimpleNamespace(stage="student"))
    assert resolve_inference_family(student) == "reconstruction"
    assert resolve_inference_family(_cfg(name, privileged=None)) == "reconstruction"
    with pytest.raises(ConfigurationError, match=r"input \+ marker"):
        resolve_inference_family(_cfg(name, privileged=SimpleNamespace(stage="teacher")))


def test_adaptive_sfc_serves_the_fixed_order_and_refuses_the_learned_one() -> None:
    name = "sfc_conformal_kspace_strategies.AdaptiveSFCHSSCStrategy"
    fixed = _cfg(name, adaptive_sfc_hssc=SimpleNamespace(learn_scan_order=False))
    assert resolve_inference_family(fixed) == "reconstruction"
    learned = _cfg(name, adaptive_sfc_hssc=SimpleNamespace(learn_scan_order=True))
    with pytest.raises(ConfigurationError, match="strategy-owned Beltrami SFC head"):
        resolve_inference_family(learned)


def test_the_reconstruction_strategy_runs_one_forward_and_takes_the_first_of_a_tuple() -> None:
    """What declaring ``reconstruction`` promises: ``model(x)`` and nothing else."""
    import torch

    from spectramr.infrastructure.inference.reconstruction_inference_strategy import (
        ReconstructionInferenceStrategy,
    )

    class _Stub(torch.nn.Module):
        calls = 0

        def forward(self, x, **kwargs):
            type(self).calls += 1
            assert not kwargs
            return 2.0 * x, {"aux": x}

    x = torch.ones(1, 1, 4, 4)
    out = ReconstructionInferenceStrategy(_Stub(), torch.device("cpu"), {}).infer(x)
    assert _Stub.calls == 1 and torch.equal(out, 2.0 * x)


def test_the_base_declares_no_family() -> None:
    assert BaseTrainingStrategy.inference_family is None


def test_no_resolution_reads_the_config_dump() -> None:
    """A dump carries every declared field, so presence in it selects nothing."""
    source = inspect.getsource(inference_factory)
    assert "model_dump" not in source and " in cfg" not in source
    assert not (Path(inference_factory.__file__).parent / "strategy_detector.py").exists()


def test_every_declared_family_names_a_registered_inference_strategy() -> None:
    known = set(_strategy_map())
    factory = TrainingStrategyFactory()
    declared = set()
    for name in factory.STRATEGY_CLASS_PATHS:
        try:
            cls = factory._load_strategy_class(name)
        except Exception:  # an optional plugin strategy that is not installed
            continue
        if cls.inference_family is not None:
            declared.add(cls.inference_family)
    assert declared and declared <= known, sorted(declared - known)


def _strategy_map() -> dict[str, type]:
    source = inspect.getsource(InferenceStrategyFactory.create)
    block = source[
        source.index("strategy_map = {") : source.index("}", source.index("strategy_map = {"))
    ]
    return {
        line.split('"')[1]: object for line in block.splitlines() if line.strip().startswith('"')
    }


def test_every_loadable_arm_is_served_by_a_callable_family_or_refused_with_a_reason() -> None:
    """Corpus: the strategy class's family, callable on the arm's generator, or a named need."""
    factory = TrainingStrategyFactory()
    served = refused = 0
    for path in _corpus():
        try:
            config = TrainingSettings.from_yaml(str(path))
        except Exception:
            continue
        cls = factory.get_strategy_class(config)
        expected = cls.resolve_inference_family(config)
        try:
            family = resolve_inference_family(config)
        except ConfigurationError as exc:
            message = str(exc)
            scoring = getattr(getattr(config, "validation", None), "scoring", None)
            if getattr(scoring, "test_time_optimization", None) is not None:
                # Refused first, whatever the strategy: infer has no measurement to refine against.
                assert "test_time_optimization" in message, path
                refused += 1
                continue
            assert "declares no inference family" not in message, (path, cls.__name__)
            needs = cls.resolve_inference_requirement(config)
            if expected is None:
                assert needs and needs in message, (path, cls.__name__)
            else:  # a declared single-forward family over a generator that needs more
                assert expected in SINGLE_FORWARD_FAMILIES and "also requires" in message, path
            refused += 1
            continue
        assert family == expected and family in _strategy_map(), (path, family)
        if "DiffusionTrainingStrategy" not in {k.__name__ for k in cls.__mro__}:
            assert family not in {"diffusion", "cold_diffusion"}, (path, cls.__name__)
        served += 1
    assert served > 500 and refused > 0


def test_a_served_single_forward_arm_has_a_generator_callable_with_the_input_alone() -> None:
    """Static signature check over the corpus, independent of the resolver's own refusal."""
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    populate_model_registry()
    factory = TrainingStrategyFactory()
    checked = 0
    for path in _corpus():
        try:
            config = TrainingSettings.from_yaml(str(path))
            family = resolve_inference_family(config)
        except Exception:
            continue
        entry = MODEL_REGISTRY.get(str(config.model.model_type))
        if family not in SINGLE_FORWARD_FAMILIES or entry is None:
            continue
        assert required_forward_arguments(entry["class"]) == (), (path, entry["class"].__name__)
        checked += 1
    assert checked > 300 and factory is not None
