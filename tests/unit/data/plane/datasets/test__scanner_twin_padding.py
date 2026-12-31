"""A scanner with fewer coils than the run: its items are those of its own coil count, with zero
channels after them, which change nothing in data consistency. SIMULATED."""

import pytest
import torch

pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_padding import COIL_KEYS
from spectramr.infrastructure.physics.fft_ops import ifft2c
from spectramr.models.generators.unrolled_reconstruction_generator import (
    UnrolledReconstructionGenerator,
)

N = 64
SEEDS = {
    "patient_class": "brain/healthy", "preset": "a", "patient_seed": 3, "item_seed": 5,
    "coil_seed": 1,
}  # fmt: skip
T1W = {"tr_ms": 500, "te_ms": 15}


def _item(width: int, own: int | None, item: str = "scan", kspace: bool = True, **preset):
    scanner = {"snr0": {"brain": 6.0}, "acceleration": 2.0, "center_fraction": 0.2, **preset}
    if own is not None:
        scanner["n_coils"] = own
    protocols = {"t1w": T1W, "pdw": {"tr_ms": 4000, "te_ms": 15}}
    names = ["t1w"] if item == "scan" else ["t1w", "pdw"]
    config = ScannerTwinConfigSchema.model_validate(
        {
            "matrix": N, "patients": ["brain/healthy"], "n_coils": width, "item": item,
            "protocols": {n: protocols[n] for n in names}, "protocol_of": {"brain": names},
            "scanners": {"a": scanner},
        }
    )  # fmt: skip
    twin = TwinScanner(config, serves_kspace=kspace)
    return twin.build("t1w" if item == "scan" else item, **SEEDS)


@pytest.mark.parametrize(
    "item,kspace,preset",
    [
        ("scan", True, {}),
        ("scan", True, {"coils": {"maps": "espirit", "map_phase": "first_coil",
                                  "maps_acs_lines": 20},
                                  "center_fraction": 0.4}),
        ("scan", False, {"coils": {"noise_covariance": [[[1.0, 0.0], [0.3, 0.1]],
                                                        [[0.3, -0.1], [1.0, 0.0]]]}}),
        ("session", False, {}),
    ],
)  # fmt: skip
def test_the_padded_item_is_the_unpadded_one_beside_zeros(item, kspace, preset):
    own = _item(2, None, item, kspace, **preset)
    wide = _item(5, 2, item, kspace, **preset)
    assert wide["metadata"]["n_coils"] == 2 and "n_coils" not in own["metadata"]
    for key, value in own.items():
        if not isinstance(value, torch.Tensor):
            continue
        if key in COIL_KEYS and value.is_complex():
            assert wide[key].shape[-3] == 5 and not wide[key][..., 2:, :, :].any(), key
            assert torch.equal(wide[key][..., :2, :, :], value), key
        else:
            assert torch.equal(wide[key], value), key


def test_a_single_coil_scanner_is_served_beside_wider_ones():
    item = _item(4, 1)
    assert item["measured_kspace"].shape == (4, N, N) and not item["measured_kspace"][1:].any()
    assert item["measured_kspace"][0].abs().sum() > 0


def test_zero_coils_change_nothing_in_the_data_consistency_of_a_network():
    item, wide = _item(2, None), _item(5, 2)

    def run(batch, coils):
        torch.manual_seed(0)
        model = UnrolledReconstructionGenerator(
            in_channels=2, out_channels=2, image_size=(N, N), num_cascades=3, features=8,
            num_coils=coils, output_activation="none", residual=False, learnable_dc=True,
        )  # fmt: skip
        maps, kspace = batch["sensitivity_complex"][None], batch["measured_kspace"][None]
        image = (maps.conj() * ifft2c(kspace)).sum(1)
        x = torch.stack([image.real, image.imag], 1)
        return model(x, kspace_measured=kspace, mask=batch["mask"][None], sensitivity_maps=maps)

    torch.testing.assert_close(run(wide, 5), run(item, 2), rtol=0, atol=1e-6)


def test_a_scanner_with_more_coils_than_the_run_is_refused():
    with pytest.raises(ValueError, match=r"scanners\.a\.n_coils 8 is above"):
        _item(4, 8)


def test_noise_covariance_has_the_rows_of_its_own_scanner():
    with pytest.raises(ValueError, match="noise_covariance needs 1 rows"):
        _item(
            4, 1, coils={"noise_covariance": [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]]}
        )
