"""Off-grid graph path: nodes from the acquired trajectory, image by adjoint NUFFT (#2142)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.plane.project.non_cartesian import NonCartesianSimulationTransform
from spectramr.infrastructure.training.strategies import offgrid_graph_path as ogp
from spectramr.infrastructure.training.strategies.offgrid_graph_path import (
    OffGridGraphPath,
    select_slice_samples,
)
from spectramr.infrastructure.training.strategies.physics_driven_strategy import (
    PhysicsDrivenTrainingStrategy,
)
from spectramr.models.generators import graph_unet_generator  # noqa: F401  (registers)
from spectramr.models.registry import get_model_class
from tests.utils.tkbn_oracle import (
    needs_tkbn,
    tkbn_backend,  # noqa: F401
)

pytestmark = pytest.mark.usefixtures("tkbn_backend")


SIZE = 32


def _phantom() -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    disc = (((yy - SIZE // 2) ** 2 + (xx - SIZE // 2) ** 2) < (SIZE // 3) ** 2).float()
    return disc.view(1, SIZE, SIZE, 1)


def _batch_context() -> dict:
    """What the loader delivers for one spiral slice, collated to a batch of one."""
    image = _phantom()
    subject = tio.Subject(
        input=tio.ScalarImage(tensor=image), target=tio.ScalarImage(tensor=image.clone())
    )
    out = NonCartesianSimulationTransform(pattern="spiral", im_size=(SIZE, SIZE))(subject)
    return {
        "hr": out["target"].data[..., 0].unsqueeze(0),
        "measured_kspace": out["measured_kspace"].unsqueeze(0),  # (B, D, C, N)
        "trajectory": out["trajectory"].unsqueeze(0),
        "dcf": out["dcf"].unsqueeze(0),
    }


def _dc_config(enabled=True, method="gradient", weight=1.0, backend="torchkbnufft"):
    dc = SimpleNamespace(enabled=enabled, method=method, weight=weight)
    data = SimpleNamespace(nufft_backend=backend)
    return SimpleNamespace(physics=SimpleNamespace(data_consistency=dc), data=data)


def _tiny_graph_unet(**kwargs):
    cls = get_model_class("graph_unet")
    return cls(
        in_channels=1,
        out_channels=1,
        hidden_dim=8,
        depth=1,
        k_neighbors=4,
        image_size=(SIZE, SIZE),
        node_source="trajectory",
        time_embedding_dim=0,
        **kwargs,
    )


def test_select_slice_samples_picks_the_patch_slice():
    measured = torch.arange(2 * 3 * 4, dtype=torch.float32).view(2, 3, 1, 4)
    location = torch.tensor([[0, 0, 2, 8, 8, 3], [0, 0, 1, 8, 8, 2]])
    out = select_slice_samples(measured, location, num_images=2)
    assert torch.equal(out[0], measured[0, 2]) and torch.equal(out[1], measured[1, 1])
    assert select_slice_samples(measured, None, num_images=6).shape == (6, 1, 4)
    with pytest.raises(ValueError, match="location"):
        select_slice_samples(measured, None, num_images=2)
    with pytest.raises(ValueError, match="coil"):
        select_slice_samples(torch.zeros(1, 2, 4), None, num_images=1)


def test_unknown_dc_method_raises():
    with pytest.raises(ValueError, match="gradient"):
        OffGridGraphPath(_dc_config(method="projection_2d_consistency"))
    assert OffGridGraphPath(_dc_config(enabled=False, method="anything")).dc_method is None


@needs_tkbn
def test_nodes_carry_the_trajectory_and_the_adjoint_is_on_the_object_scale():
    context = _batch_context()
    seen = {}

    def identity_samples(nodes):
        seen["nodes"] = nodes
        return nodes[..., :2]

    path = OffGridGraphPath(_dc_config(enabled=False))
    image = path(identity_samples, context)
    nodes = seen["nodes"]
    traj = context["trajectory"][0]
    assert nodes.shape == (1, traj.shape[-1], 5)
    assert torch.allclose(nodes[0, :, 2:4], (traj / torch.pi).t())
    assert torch.allclose(nodes[0, :, 4], context["dcf"][0])
    assert image.shape == (1, 1, SIZE, SIZE)
    inside = context["hr"][0, 0] > 0
    ratio = image[0, 0][inside].mean() / context["hr"][0, 0][inside].mean()
    assert 0.3 < float(ratio) < 3.0


@pytest.mark.parametrize(("method", "weight"), [("gradient", 1.0), ("replace", 0.5)])
@needs_tkbn
def test_each_dc_mode_keeps_the_object_scale(method, weight):
    context = _batch_context()
    path = OffGridGraphPath(_dc_config(method=method, weight=weight))
    image = path(lambda n: torch.zeros_like(n[..., :2]), context)
    inside = context["hr"][0, 0] > 0
    ratio = image[0, 0][inside].mean() / context["hr"][0, 0][inside].mean()
    assert 0.1 < float(ratio) < 3.0


def test_hard_replace_raises_because_every_sample_is_acquired():
    with pytest.raises(ValueError, match="never reaches"):
        OffGridGraphPath(_dc_config(method="replace", weight=1.0))


@needs_tkbn
def test_off_resonance_changes_the_measurement_the_nodes_see():
    context = _batch_context()
    captured = []
    path = OffGridGraphPath(_dc_config(enabled=False))
    path(lambda n: captured.append(n) or n[..., :2], context)
    b0 = torch.full((1, 1, SIZE, SIZE), 100.0)
    path(lambda n: captured.append(n) or n[..., :2], context, b0)
    assert not torch.allclose(captured[0][..., :2], captured[1][..., :2])


@needs_tkbn
def test_reachability_registry_to_physics_driven_strategy():
    """registry -> graph_unet(node_source=trajectory) -> PhysicsDriven runs the off-grid path."""
    generator = _tiny_graph_unet()
    env = MagicMock()
    env.device = torch.device("cpu")
    env.generator = generator
    env.models = {"generator": generator}
    env.config.physics.b0_simulation.enabled = False
    env.config.physics.field_strength = 0.3
    env.config.physics.pinn.enabled = False
    env.config.physics.data_consistency = _dc_config().physics.data_consistency
    env.config.optimization.precision.dtype = "float32"
    env.config.optimization.gradient.clip.method = "norm"
    env.config.optimization.gradient.clip.value = 1.0
    env.config.optimization.gradient.activation_offload = "none"
    env.config.metrics.train_metric_interval = 0
    env.config.training.max_iterations = 0
    env.config.model.model_type = "graph_unet"
    env.config.data.nufft_backend = "native"
    strategy = PhysicsDrivenTrainingStrategy(env=env, logging_service=MagicMock())
    assert isinstance(strategy._offgrid_path, OffGridGraphPath)
    assert strategy._offgrid_path.provenance()["nufft_backend"] == "native"
    # The declared DC is live on this path, so the inert-DC refusal must not stop the arm.
    assert strategy._offgrid_path.dc_method == "gradient"

    context = _batch_context()
    with (
        patch.object(
            ogp, "NonCartesianDataConsistency", wraps=ogp.NonCartesianDataConsistency
        ) as dc,
        patch.object(
            generator, "_trajectory_adjacency", wraps=generator._trajectory_adjacency
        ) as knn,
    ):
        pred, _ = strategy._generate_predictions(torch.zeros(1, 1, SIZE, SIZE), {}, context)
        val = strategy._validation_forward(torch.zeros(1, 1, SIZE, SIZE), context)
    assert pred.shape == val.shape == (1, 1, SIZE, SIZE)
    assert pred.requires_grad
    assert dc.called and knn.called
    key = next(iter(generator._node_adjacency))
    assert key[0] == context["trajectory"].shape[-1]


def test_gat_cap_pools_along_the_readout():
    generator = _tiny_graph_unet(backbone_type="gat_unet", num_heads=2, gat_max_nodes=100)
    nodes = torch.randn(1, 768, 5)
    out = generator(nodes)
    assert out.shape == (1, 768, 2)
    assert next(iter(generator._node_adjacency))[0] <= 100


def test_the_gain_of_one_trajectory_is_not_used_for_another():
    path = OffGridGraphPath(_dc_config(enabled=False, backend="native"))
    size, device = (SIZE, SIZE), torch.device("cpu")
    line = torch.linspace(-torch.pi, torch.pi * (1 - 2 / SIZE), SIZE)
    grid = torch.stack([g.reshape(-1) for g in torch.meshgrid(line, line, indexing="ij")])
    uniform = torch.ones(1, 1, grid.shape[-1])
    first = path._adjoint_gain(grid, uniform, size, device)
    assert first.isfinite() and torch.equal(
        path._adjoint_gain(grid.clone(), uniform.clone(), size, device), first
    )
    assert path._adjoint_gain(0.5 * grid, uniform, size, device).isnan()
    assert path._adjoint_gain(grid, 2 * uniform, size, device).isnan()
    # Another length is another entry, so it gets a gain of its own.
    assert path._adjoint_gain(grid[:, ::2], uniform[..., ::2], size, device).isfinite()


def _identity_image(backend: str) -> torch.Tensor:
    path = OffGridGraphPath(_dc_config(enabled=False, backend=backend))
    return path(lambda nodes: nodes[..., :2], _batch_context())


@needs_tkbn
def test_the_native_backend_gives_the_torchkbnufft_image():
    # The gain normalisation divides out each back end own scale, so the images agree.
    ref, got = _identity_image("torchkbnufft"), _identity_image("native")
    assert float((got - ref).norm() / ref.norm()) < 5e-3


@needs_tkbn
def test_the_adjoint_takes_the_configured_backend(monkeypatch):
    seen = []
    real = ogp.nufft_dispatch.adjoint
    path = OffGridGraphPath(_dc_config(enabled=False, backend="native"))
    context = _batch_context()  # the simulation transform runs its own adjoint
    monkeypatch.setattr(
        ogp.nufft_dispatch, "adjoint", lambda be, *a: seen.append(be) or real(be, *a)
    )
    path(lambda nodes: nodes[..., :2], context)
    assert seen and set(seen) == {"native"}


def test_an_unknown_backend_raises_at_construction():
    with pytest.raises(ValueError, match="nufft_backend must be one of"):
        OffGridGraphPath(_dc_config(backend="finufft"))


def test_provenance_names_the_backend():
    assert OffGridGraphPath(_dc_config(backend="native")).provenance()["nufft_backend"] == "native"


def _resimulated(backend: str) -> tuple[torch.Tensor, dict]:
    ctx = _batch_context()
    path = OffGridGraphPath(_dc_config(enabled=False, backend=backend))
    traj, y = ctx["trajectory"][0].float(), ctx["measured_kspace"][:, 0].to(torch.complex64)
    b0 = torch.linspace(-80.0, 80.0, SIZE * SIZE).view(1, 1, SIZE, SIZE)
    return path._with_off_resonance(y, ctx["hr"], b0, traj, (SIZE, SIZE)), ctx


@needs_tkbn
def test_the_transition_resimulation_matches_the_old_pair_of_operators():
    # Before routing: NUFFTForwardModel for the clean term, batch-expanded trajectories.
    from spectramr.infrastructure.physics.nufft.time_segmented_nufft import TimeSegmentedNUFFT
    from spectramr.infrastructure.physics.nufft_ops import NUFFTForwardModel
    from spectramr.infrastructure.physics.trajectories import spiral_readout_times

    got, ctx = _resimulated("torchkbnufft")
    traj = ctx["trajectory"][0].float()
    bt = traj.unsqueeze(0).expand(1, -1, -1)
    image, y = ctx["hr"].to(torch.complex64), ctx["measured_kspace"][:, 0].to(torch.complex64)
    omega = 2.0 * torch.pi * torch.linspace(-80.0, 80.0, SIZE * SIZE).view(1, 1, SIZE, SIZE)
    t = spiral_readout_times((SIZE, SIZE), traj.shape[-1])
    clean = NUFFTForwardModel(im_size=(SIZE, SIZE)).forward_project(image, bt)
    bad = TimeSegmentedNUFFT(image_shape=(SIZE, SIZE))(image, omega, bt, readout_times=t)
    alpha = y.abs().pow(2).sum((1, 2), keepdim=True).sqrt() / clean.abs().pow(2).sum(
        (1, 2), keepdim=True
    ).sqrt()
    ref = y + alpha * (bad - clean)
    assert float((got - ref).abs().max() / ref.abs().max()) < 1e-5


def test_the_dc_layer_takes_the_run_backend():
    path = OffGridGraphPath(_dc_config(backend="native"))
    assert path._dc_layer((SIZE, SIZE), torch.device("cpu")).operator.nufft_backend == "native"


@needs_tkbn
def test_native_resimulation_agrees_with_the_transition_backend():
    ref, _ = _resimulated("torchkbnufft")
    got, _ = _resimulated("native")
    assert float((got - ref).abs().max() / ref.abs().max()) < 5e-3
