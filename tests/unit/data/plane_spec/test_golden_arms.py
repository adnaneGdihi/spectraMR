"""Spec validation over the golden arms (DIRECTOR_WIRING section 5.1): each arm's ``PlaneSpec``
from its real settings goes through Rust's check. A ported route must pass once Rust serves the
whole spec; a route with no plane dataset, or no derived options, is refused naming it.
"""

from pathlib import Path

import pytest
import yaml

pytest.importorskip("spectramr_io")

from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.data.plane_spec.spec import build_plane_spec
from spectramr.data.plane_spec.validate import validate_plane_spec

_EXPERIMENTS = Path(__file__).resolve().parents[4] / "experiments"

FASTMRI = (
    "active/experiment_12_pinn_reconstruction.yaml",
    "active/experiment_40_zero_shot_cold_diffusion.yaml",
    "active/experiment_93_fourier_vs._wavelet_kan_vae.yaml",
)
#: fastMRI arms with a coil mode that does not compress, planted with ``num_virtual_coils``.
FASTMRI_INERT = (
    "active/experiment_11_fourier_bridge.yaml",
    "active/experiment_11e_nafnet_fourier.yaml",
    "active/experiment_11b_diff_varnet_fourier.yaml",
)
NIFTI_PAIRED = "active/experiment_32a_vae_ulf_to_hf_paired_CORRECTED.yaml"
SLICE_NPY = "active/experiment_32a_vae_hf_multicontrast.yaml"
M4RAW_SINGLE_CONTRAST = "inprogress/exp_11_variant/exp11v_11b_diff_varnet.yaml"
M4RAW_CROSS_CONTRAST = "inprogress/kspace_filling/experiment_cross_contrast_kspace_diffusion.yaml"
#: Split training targets; the chain measures the k-space scale on the input.
M4RAW_SPLITS = (
    "inprogress/n2n/n2n_a_r2r_single_ex_m4raw.yaml",
    "inprogress/n2n/n2n_g_nullspace_r2r_m4raw.yaml",
)
#: Arm -> the route the code resolves (``route_for``), which no plane dataset serves.
UNPORTED: dict[str, str] = {
    "active/experiment_phase5_physics_unrolled.yaml": "image_folder",
    "inprogress/dispersion_bloch_ae/dlbae_brain_5field.yaml": "mrixfields",
    "inprogress/mrixfields2026/baselines/baseline_cut_task1.yaml": "mrixfields",
}
#: Routed to the source ``ismrmrd``; they declare ``reconspace`` for the size and the scale.
ISMRMRD = (
    "inprogress/trajectory_recon/exp_vf_35_spiral_v2.yaml",
    "inprogress/trajectory_recon/exp_vf_35_spiral_baseline_v2.yaml",
)
#: Served by the source ``bart_kspace_radial``, its recon the heads.
BART_RADIAL = (
    "inprogress/vf/exp_vf_21_dual_echo_phase_b0_sim_v2.yaml",
    "inprogress/vf/exp_vf_29_bssfp_banding_b0_real_v2.yaml",
    "inprogress/vf/exp_vf_29_bssfp_banding_b0_real_baseline_v2.yaml",
)
#: Radial BART arms whose chain compresses with SVD: refused by name (owner ruling 2026-12-07).
BART_SVD = (
    "inprogress/vf/exp_vf_25_epi_geometric_shift_b0_sim_v2.yaml",
    "inprogress/vf/exp_vf_26_fid_navigator_b0_sim_v2.yaml",
)
SYNTHETIC = "active/dummy_kspace_cold_diffusion.yaml"
#: Listed under ``mrixfields`` in the design; ``route_for`` sends it to ``m4raw``.
MULTIFIELD = "inprogress/acq_hypernetwork/lcah_recon_multifield.yaml"


def _spec(arm: str):
    return build_plane_spec(TrainingSettings.from_yaml(_EXPERIMENTS / arm))


def _refusal(arm: str) -> PlaneRefused:
    """The refusal of the arm, whether the builder or Rust's check raises it."""
    try:
        spec = _spec(arm)
    except PlaneRefused as err:
        return err
    with pytest.raises(PlaneRefused) as err:
        validate_plane_spec(spec)
    return err.value


@pytest.mark.parametrize(
    "arm",
    (
        *FASTMRI,
        NIFTI_PAIRED,
        SLICE_NPY,
        M4RAW_SINGLE_CONTRAST,
        M4RAW_CROSS_CONTRAST,
        *M4RAW_SPLITS,
        SYNTHETIC,
        *BART_RADIAL,
    ),
)
def test_a_ported_arm_is_accepted_and_returns_its_digest(arm):
    spec = _spec(arm)
    assert validate_plane_spec(spec) == spec.digest()


@pytest.mark.parametrize("arm", BART_SVD)
def test_a_bart_arm_whose_chain_compresses_with_svd_is_refused_by_name(arm):
    from spectramr.data.plane_spec.errors import SVD_CHAIN_OWNED_MESSAGE

    with pytest.raises(ValueError) as err:
        _spec(arm)
    assert str(err.value) == SVD_CHAIN_OWNED_MESSAGE


@pytest.mark.parametrize("arm", ISMRMRD)
def test_a_vf_35_arm_declares_reconspace_and_is_accepted(arm):
    spec = _spec(arm)
    assert b'"trajectory_scale":"reconspace"' in spec.to_bytes()
    assert validate_plane_spec(spec) == spec.digest()


def _with_inert_coils(arm: str, tmp_path: Path) -> TrainingSettings:
    """``arm`` with ``num_virtual_coils: 2`` added under its non-compressing coil mode."""
    raw = yaml.safe_load((_EXPERIMENTS / arm).read_text())
    raw["data"].setdefault("coils", {})["num_virtual_coils"] = 2
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(raw))
    return TrainingSettings.from_yaml(path)


@pytest.mark.parametrize("arm", FASTMRI_INERT)
def test_a_fastmri_arm_with_an_option_nothing_reads_is_refused_as_the_dataset_refuses_it(
    arm, tmp_path
):
    with pytest.raises(ValueError, match=r"^\[UniversalMRIDataset\] num_virtual_coils=2 with"):
        build_plane_spec(_with_inert_coils(arm, tmp_path))


@pytest.mark.parametrize(("arm", "route"), UNPORTED.items())
def test_an_unported_route_is_refused_naming_it(arm, route):
    err = _refusal(arm)
    assert (err.area, err.kind, err.option) == ("dataset", route, None)
    assert route in str(err) and "no derived options" not in str(err)


def test_the_multifield_arm_routes_to_m4raw_and_is_accepted_there():
    spec = _spec(MULTIFIELD)
    assert {(d["kind"], d["options"]["group"]) for d in spec.datasets} == {
        ("m4raw_group", "repetitions")
    }
    assert validate_plane_spec(spec) == spec.digest()


@pytest.mark.parametrize("arm", M4RAW_SPLITS)
def test_a_split_arm_serves_the_measured_input_unsplit_as_a_one_slot_stack(arm):
    train, val = _spec(arm).datasets
    assert train["options"]["repetition_stack"] is True
    assert "input_measured" not in train["options"] and "input_measured" not in val["options"]


def test_the_cross_contrast_arm_declares_its_layout():
    train, _ = _spec(M4RAW_CROSS_CONTRAST).datasets
    assert train["options"]["source_layout"] == "separate"
