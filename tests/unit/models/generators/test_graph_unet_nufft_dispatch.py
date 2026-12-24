"""graph_unet's image helpers take the NUFFT from the shared dispatch, and old checkpoints still load."""

import pytest
import torch

from spectramr.infrastructure.physics import fft_ops
from spectramr.infrastructure.physics.nufft import dispatch as nufft_dispatch
from spectramr.models.generators import graph_unet_generator as gug
from tests.utils.tkbn_oracle import require_tkbn


def _gen() -> gug.GraphUNetGenerator:
    torch.manual_seed(0)
    return gug.GraphUNetGenerator(
        in_channels=1, out_channels=1, hidden_dim=8, depth=1, k_neighbors=8, image_size=(16, 16)
    )


def _b0() -> gug.B0AwareGraphUNet:
    torch.manual_seed(0)
    return gug.B0AwareGraphUNet(hidden_dim=8, depth=1, k_neighbors=4, im_size=(16, 16))


@pytest.mark.parametrize("build", [_gen, _b0])
def test_a_checkpoint_with_the_old_adjoint_tables_loads_strictly(build) -> None:
    model = build()
    state = model.state_dict()
    state["adjoint_op.table_0"] = torch.zeros(3)
    state["adjoint_op.im_size"] = torch.tensor([16, 16])
    model.load_state_dict(state, strict=True)
    assert not any(k.startswith("adjoint_op.") for k in model.state_dict())


@pytest.mark.parametrize("build", [_gen, _b0])
def test_only_the_retired_adjoint_keys_are_dropped(build) -> None:
    # Planted: any other unexpected key must still fail a strict load.
    state = build().state_dict()
    state["adjoint_opx.table_0"] = torch.zeros(3)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        build().load_state_dict(state, strict=True)


def test_predict_image_grids_nodes_through_the_dispatch(monkeypatch) -> None:
    seen = {}

    def spy(backend, kspace, traj, im_size):
        seen.update(backend=backend, shape=tuple(kspace.shape), traj=tuple(traj.shape), hw=im_size)
        return torch.ones(kspace.shape[0], 1, *im_size, dtype=torch.complex64)

    monkeypatch.setattr(gug.nufft_dispatch, "adjoint", spy)
    model = _gen()
    model.cached_coords = torch.rand(64, 2) * 2 - 1
    out = model.predict_image(torch.rand(2, 64, 2))
    assert seen == {
        "backend": nufft_dispatch.DEFAULT,
        "shape": (2, 1, 64),
        "traj": (2, 64),
        "hw": (16, 16),
    }
    assert out.shape == (2, 1, 16, 16)


@pytest.mark.differential
def test_predict_image_agrees_with_torchkbnufft() -> None:
    tkbn = require_tkbn()
    model = _gen()
    model.cached_coords = torch.rand(64, 2) * 2 - 1
    nodes = torch.randn(1, 64, 2)
    kspace = torch.complex(nodes[..., 0], nodes[..., 1]).unsqueeze(1)
    ref = tkbn.KbNufftAdjoint(im_size=(16, 16))(kspace, model.cached_coords.t() * torch.pi).abs()
    got = model.predict_image(nodes)
    assert float((got - ref).norm() / ref.norm()) < 3e-3


def test_no_module_holds_its_own_torchkbnufft() -> None:
    assert not hasattr(gug, "tkbn")
    assert not hasattr(fft_ops, "NUFFTOperators")
