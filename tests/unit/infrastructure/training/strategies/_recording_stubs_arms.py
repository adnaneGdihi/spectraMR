"""Stand-ins, batch fields and loaders for the arms that needed a configuration fix; fills the shared tables."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.index.solver_items_record import (
    ARRAY_KEY,
    ITEM_KEY,
    REFERENCE_KEY,
    Reference,
    SolverItem,
)
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.models.construction.construct import construct_generator
from spectramr.models.generators.mrf_models import MRFTangentScore
from spectramr.models.generators.multi_contrast_unrolled_mapping import (
    MultiContrastUnrolledMapping,
)
from spectramr.models.generators.slice_to_volume_flow_generator import (
    SliceToVolumeFlowGenerator,
)
from spectramr.models.generators.solver_seats import SeatedGenerator

from ._diffusion_golden import B, GoldenStub
from ._diffusion_golden import H as SIZE
from ._strategy_recording_stubs import FIELDS, LOADERS, REAL, _rand

#: Contrasts, coils and echoes of the mapping and solver-item batches.
CONTRASTS, COILS, ECHOES = 6, 4, 8


def _slice_to_volume_flow(model: dict[str, Any]) -> SliceToVolumeFlowGenerator:
    """Its own random autoencoder stands in for the stage-1 checkpoint."""
    net = SliceToVolumeFlowGenerator(**model["model_kwargs"])
    net.load_autoencoder_state(net.autoencoder.state_dict(), freeze=True, source="recording")
    return net


REAL.update(
    slice_to_volume_flow=_slice_to_volume_flow,
    # Real norm layers: the TTA freeze selects parameters by name.
    tta_unet=lambda m: construct_generator(
        model_type=m["model_type"],
        in_channels=m["in_channels"],
        out_channels=m["out_channels"],
        **m["model_kwargs"],
    ),
    mc_mapping=lambda m: MultiContrastUnrolledMapping(
        in_channels=m["in_channels"], out_channels=m["out_channels"], **m["model_kwargs"]
    ),
    mrf_tangent=lambda m: MRFTangentScore(**m["model_kwargs"]),
    # No seats: the arm's one solver sits behind the network and runs in validation only.
    seated=lambda m: SeatedGenerator(
        GoldenStub(), {}, reads="image", in_channels=m["in_channels"], on_items=True, domain="image"
    ),
)


def _maps(seed: int, low: float, high: float) -> torch.Tensor:
    return low + (high - low) * _rand(B, 1, SIZE, SIZE, seed=seed)


def _coil_maps(config: Any) -> torch.Tensor:
    return torch.full((B, COILS, SIZE, SIZE), 1 / COILS**0.5, dtype=torch.complex64)


def _contrast_kspace(config: Any) -> torch.Tensor:
    return fft2c(_rand(B, CONTRASTS, COILS, SIZE, SIZE, seed=21) + 0j) * 0.05


def _protocols(config: Any) -> list[dict[str, float]]:
    rows = [(500, 15, 0), (4000, 15, 0), (4000, 90, 0), (4000, 90, 1000)]
    rows += [(4000, 15, 0), (4000, 90, 1000)]
    return [{"TR_ms": tr, "TE_ms": te, "b_s_per_mm2": b} for tr, te, b in rows]


def _solver_item(config: Any) -> list[str]:
    references = {
        "echoes": Reference("", "network", None),
        "t2": Reference("s", "t2", None),
    }
    item = SolverItem(
        simulated=True,
        domain="image",
        axes=("echo", "y", "x"),
        unit="",
        holds="magnitude",
        arrays={"te": "s"},
        references=references,
    )
    return [item.dumps()]


class _Sites:
    """The two-site train loader a round controller asks for its client sizes and length."""

    def client_sizes(self) -> dict[str, int]:
        return {"site_a": 8, "site_b": 8}

    def __len__(self) -> int:
        return 8


class _SiteValidation:
    on_site: Any = None


LOADERS["FederatedReconstructionStrategy"] = lambda: {"train": _Sites(), "val": _SiteValidation()}

FIELDS.update(
    federated_client=lambda c: "site_a",
    federated_block_end=lambda c: False,
    conformal_jacobian=lambda c: _maps(31, 0.5, 1.5),
    fingerprint=lambda c: _rand(B, c.model.model_kwargs["fp_dim"], seed=32) - 0.5,
    acquisition_vector=lambda c: _rand(B, CONTRASTS, 12, seed=22),
    contrast_kspace=_contrast_kspace,
    contrast_mask=lambda c: torch.ones(B, CONTRASTS, SIZE, SIZE),
    sensitivity_complex=_coil_maps,
    reference_contrasts=lambda c: _rand(B, CONTRASTS, SIZE, SIZE, seed=23),
    acquisition_params_table=_protocols,
    t1=lambda c: _maps(24, 500.0, 2000.0),
    t2=lambda c: _maps(25, 40.0, 150.0),
    pd=lambda c: _maps(26, 0.5, 1.0),
    adc=lambda c: _maps(27, 0.0005, 0.002),
    lesion_mask=lambda c: (_maps(28, 0.0, 1.0) > 0.8).float(),
    **{
        ITEM_KEY: _solver_item,
        "file_id": lambda c: ["item-0"],
        ARRAY_KEY + "te": lambda c: [0.01 * torch.arange(1, ECHOES + 1)],
        REFERENCE_KEY + "echoes": lambda c: [_rand(ECHOES, SIZE, SIZE, seed=33)],
    },
)
