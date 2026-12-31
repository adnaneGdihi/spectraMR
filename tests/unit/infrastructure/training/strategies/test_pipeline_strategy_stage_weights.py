"""A stage loads its own stage:<name> part when the file has one, else the generator."""

from pathlib import Path

import pytest
import torch

from spectramr.infrastructure.training.strategies.pipeline_strategy import MultiTrainingStrategy
from tests.fixtures.run_state_files import write_run_state


def _strategy() -> MultiTrainingStrategy:
    return MultiTrainingStrategy.__new__(MultiTrainingStrategy)


def test_a_named_stage_part_wins(tmp_path: Path) -> None:
    a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    path = write_run_state(
        tmp_path / "best.pt", {"generator": a.state_dict(), "stage:enc": b.state_dict()}
    )
    target = torch.nn.Linear(2, 2)
    _strategy()._load_stage_weights(target, str(path), "enc")
    assert torch.equal(target.weight, b.weight)


def test_without_a_stage_part_the_generator_is_used(tmp_path: Path) -> None:
    a = torch.nn.Linear(2, 2)
    path = write_run_state(tmp_path / "best.pt", {"generator": a.state_dict()})
    target = torch.nn.Linear(2, 2)
    _strategy()._load_stage_weights(target, str(path), "enc")
    assert torch.equal(target.weight, a.weight)


def test_zero_overlap_now_raises(tmp_path: Path) -> None:
    path = write_run_state(tmp_path / "best.pt", {"generator": {"other.w": torch.zeros(1)}})
    with pytest.raises(RuntimeError, match="zero parameter names"):
        _strategy()._load_stage_weights(torch.nn.Linear(2, 2), str(path), "enc")


def test_a_stage_declaring_a_stage1_vae_is_refused() -> None:
    """Stages are built by GeneratorBuilder, which never reads ``vae_checkpoint_path``;
    accepting the knob would train the stage in a random latent space (NN3/NN8)."""
    from types import SimpleNamespace

    stage = SimpleNamespace(
        name="ldm",
        model_type="latent_diffusion",
        model_kwargs={"vae_checkpoint_path": "stage1/best.safetensors"},
    )
    with pytest.raises(ValueError, match="vae_checkpoint_path"):
        _strategy()._create_stage_model(stage)


def test_a_non_default_initialization_is_refused_before_any_stage_is_built() -> None:
    from types import SimpleNamespace

    from spectramr.config.schemas.initialization import InitializationConfigSchema

    strategy = _strategy()
    block = InitializationConfigSchema(scheme="kaiming_normal", nonlinearity="relu")
    strategy.config = SimpleNamespace(model=SimpleNamespace(initialization=block))
    with pytest.raises(ValueError, match=r"not supported by MultiTrainingStrategy.*stage model"):
        strategy._setup_strategy_specific_components()


def _stage_build(monkeypatch, native: tuple[int, ...], explicit: bool):
    """Build one stage with GeneratorBuilder stubbed; return the stubbed builder."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from spectramr.infrastructure.builders.leaf import model_builders
    from spectramr.models import registry_capability_queries

    caps = SimpleNamespace(spatial_dims=native)
    # The resolver binds get_model_capabilities into its own namespace; patch it there.
    monkeypatch.setattr(registry_capability_queries, "get_model_capabilities", lambda _name: caps)
    gb = MagicMock()
    monkeypatch.setattr(model_builders, "GeneratorBuilder", gb)
    strategy = _strategy()
    strategy.config = SimpleNamespace(model=SimpleNamespace(in_channels=1, out_channels=1))
    strategy.device = "cpu"
    stage = SimpleNamespace(
        name="s",
        model_type="stub",
        model_kwargs={},
        in_channels=1,
        out_channels=1,
        spatial_dims=2,
        model_fields_set={"spatial_dims"} if explicit else set(),
    )
    strategy._create_stage_model(stage)
    chain = gb.return_value.with_architecture.return_value
    return chain.with_input_channels.return_value.with_output_channels.return_value


def test_a_stage_builds_at_its_registry_rank_not_the_raw_default(monkeypatch) -> None:
    builder = _stage_build(monkeypatch, (3,), explicit=False)
    builder.with_injected_parameter.assert_any_call("spatial_dims", 3)


def test_a_stage_rank_its_model_cannot_run_raises(monkeypatch) -> None:
    with pytest.raises(ValueError, match="contradicts"):
        _stage_build(monkeypatch, (3,), explicit=True)


def test_stage_losses_resolve_through_the_state_key_to_stage_mapping() -> None:
    """B3-5: a routine ``outputs`` name finds the stage-keyed loss, not the L1+MSE fallback."""
    from types import SimpleNamespace

    import torch

    from spectramr.infrastructure.training.strategies.pipeline_strategy import (
        MultiTrainingStrategy as M,
    )

    fake = SimpleNamespace(
        device="cpu",
        _stage_optimizers={},
        _global_params=list,
        _replicas=M._replicas,
        _state_stage={"output": "coarse"},
        _stage_losses={"coarse": {"l1": torch.nn.L1Loss()}},
        _stage_live_weight=lambda stage, name: 10.0,
        _step_stage_optimizers=lambda *a: {},
    )
    fake._compute_stage_losses = lambda *a: M._compute_stage_losses(fake, *a)
    out = M._aggregate_stage_losses(fake, {"output": torch.ones(2, 1, 4, 4)}, torch.zeros(2, 1, 4, 4), 0)
    assert out["coarse/l1"].item() == 10.0
    assert "loss_mse" not in out


def test_no_stage_loss_raises_instead_of_an_implicit_l1_mse() -> None:
    from types import SimpleNamespace

    import pytest
    import torch

    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.pipeline_strategy import (
        MultiTrainingStrategy as M,
    )

    fake = SimpleNamespace(
        device="cpu",
        _stage_optimizers={},
        _global_params=list,
        _replicas=M._replicas,
        _state_stage={},
        _stage_losses={},
        _step_stage_optimizers=lambda *a: {},
        _compute_stage_losses=lambda *a: {},
    )
    with pytest.raises(ConfigurationError, match="No stage produced a loss"):
        M._aggregate_stage_losses(
            fake, {"output": torch.ones(1, 1, 2, 2)}, torch.zeros(1, 1, 2, 2), 0
        )


def test_stage_weight_follows_the_live_warmup() -> None:
    from types import SimpleNamespace

    from spectramr.config.schemas.loss import LossConfigSchema
    from spectramr.infrastructure.training.loop_state import LoopState
    from spectramr.infrastructure.training.strategies.pipeline_strategy import (
        MultiTrainingStrategy as M,
    )
    from spectramr.models.losses.weights import build_loss_weight_table

    cfg = LossConfigSchema(reconstruction={"lambda_l1": 3.0, "warmup_iterations": 100})
    fake = SimpleNamespace(
        _stage_weight_tables={"s": build_loss_weight_table(cfg)},
        loop_state=LoopState(iteration=0, epoch=0),
    )
    assert M._stage_live_weight(fake, "s", "l1") == 0.0
    fake.loop_state = LoopState(iteration=100, epoch=0)
    assert M._stage_live_weight(fake, "s", "l1") == 3.0


def test_a_stage_writing_two_image_state_keys_is_counted_once() -> None:
    """Item 25: both keys map to one stage, so its loss enters g_total_loss a single time."""
    from types import SimpleNamespace

    import torch

    from spectramr.infrastructure.training.strategies.pipeline_strategy import (
        MultiTrainingStrategy as M,
    )

    fake = SimpleNamespace(
        device="cpu",
        _stage_optimizers={},
        _global_params=list,
        _replicas=M._replicas,
        _state_stage={"out_a": "coarse", "out_b": "coarse"},
        _stage_losses={"coarse": {"l1": torch.nn.L1Loss()}},
        _stage_live_weight=lambda stage, name: 10.0,
        _step_stage_optimizers=lambda *a: {},
    )
    fake._compute_stage_losses = lambda *a: M._compute_stage_losses(fake, *a)
    state = {"out_a": torch.ones(2, 1, 4, 4), "out_b": torch.ones(2, 1, 4, 4)}
    out = M._aggregate_stage_losses(fake, state, torch.zeros(2, 1, 4, 4), 0)
    assert out["g_total_loss"].item() == 10.0


# --- a stage's own model_kwargs: the judge the top-level build uses (step 2b) -------------


@pytest.fixture
def _registry():
    from spectramr.models.init_registry import populate_model_registry

    populate_model_registry()


@pytest.mark.parametrize(
    ("model_type", "key", "why"),
    [
        ("dummy", "not_a_parameter", "does not declare it"),  # a signature without **kwargs
        ("enhanced_deep_unet", "time_dim", "map_generator_params drops it"),  # the mapper strips it
        ("kspace_cold_diffusion", "dropout", "never reaches"),  # the closed key set refuses it
    ],
)
def test_a_stage_key_the_constructor_does_not_declare_is_refused(
    _registry, model_type: str, key: str, why: str
) -> None:
    """PLANTED: each strip route, refused with the stage's dotted path before any build."""
    from types import SimpleNamespace

    stage = SimpleNamespace(name="s", model_type=model_type, model_kwargs={key: 1})
    with pytest.raises(ValueError) as info:
        _strategy()._create_stage_model(stage, 2)
    message = str(info.value)
    assert f"training.multi.stages[2].model_kwargs.{key}" in message
    assert repr(model_type) in message and why in message


def test_a_stage_key_the_constructor_declares_is_not_refused(_registry) -> None:
    from spectramr.infrastructure.builders.model_kwarg_relocations import (
        refuse_node_model_kwargs,
    )

    refuse_node_model_kwargs("dummy", {"in_channels": 2}, "training.multi.stages[0].model_kwargs")
    # A key the closed generator declares is not refused.
    refuse_node_model_kwargs(
        "kspace_cold_diffusion", {"base_channels": 32}, "training.multi.stages[0].model_kwargs"
    )


def test_a_stage_key_with_a_scoped_relocation_names_its_new_home(_registry) -> None:
    """PLANTED: a key #4199 moved for disentangled_mri; the stage refusal says where it went."""
    from spectramr.infrastructure.builders.model_kwarg_relocations import (
        refuse_node_model_kwargs,
    )

    with pytest.raises(ValueError) as info:
        refuse_node_model_kwargs(
            "disentangled_mri", {"enable_pcgrad": True}, "training.multi.stages[1].model_kwargs"
        )
    message = str(info.value)
    assert "training.multi.stages[1].model_kwargs.enable_pcgrad" in message
    assert "moved to training.disentangled.enable_pcgrad" in message


def test_an_undeclared_key_in_a_pipeline_stage_node_is_refused(_registry) -> None:
    """PLANTED: the closed key set applies to a stage node, not only to the authored arm."""
    from spectramr.infrastructure.builders.model_kwarg_relocations import (
        refuse_node_model_kwargs,
    )

    with pytest.raises(ValueError, match=r"stages\[1\]\.model_kwargs\.n_diffusion_steps never reaches"):
        refuse_node_model_kwargs(
            "kspace_cold_diffusion", {"n_diffusion_steps": 4}, "training.multi.stages[1].model_kwargs"
        )
