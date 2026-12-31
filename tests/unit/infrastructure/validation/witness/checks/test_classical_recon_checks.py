"""Planted violations for ``classical_recon.requirements_met``, one per rule."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data.processing import DataProcessingConfigSchema
from spectramr.data.chain.normalization_plan import CHAIN_FIELD_OF_KNOB
from spectramr.infrastructure.solver_seats.masks import SAMPLINGS
from spectramr.infrastructure.training.utils import domain_inference
from spectramr.infrastructure.validation.witness.checks import classical_recon_checks as crc

META = {
    "name": "cg_sense",
    "family": "parallel_imaging",
    "trajectory": "cartesian",
    "task": "reconstruction",
    "required": ["mask", "maps"],
    "workflows": ["mri_structural"],
    "arrays": {},
    "coupled": [],
    "input_domain": "kspace",
    "output_domain": "image",
    "outputs": [("image", "complex64", "as_input")],
    "sampling": "any",
    "quality": [],
    "voxelwise": False,
}


@pytest.fixture(autouse=True)
def _kspace_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(domain_inference, "loader_serves_kspace", lambda settings: True)


def _settings(
    *,
    maps_root: str | None = "maps",
    transforms: tuple[str, ...] = ("complementary_rep_masking",),
    log_scaling: bool = False,
    regime: str | None = "mri_structural",
    output_transform: str | None = "sense_magnitude",
    trajectory: str | None = None,
    acceleration: float | None = None,
    scan_defaults: dict[str, object] | None = None,
) -> SimpleNamespace:
    declared = DataProcessingConfigSchema(
        enable_log_scaling=log_scaling, enable_kspace_normalization=log_scaling
    )
    processing = SimpleNamespace(
        transforms=[SimpleNamespace(name=n) for n in transforms],
        **{name: getattr(declared, name) for name in CHAIN_FIELD_OF_KNOB},
    )
    return SimpleNamespace(
        model=SimpleNamespace(
            model_type="classical_recon",
            in_channels=8,
            out_channels=2,
            spatial_dims=2,
            model_kwargs={},
        ),
        physics=SimpleNamespace(digital_twin=None),
        data=SimpleNamespace(
            coil_maps_root=maps_root,
            coils=None,
            acquisition=None,
            trajectory=trajectory,
            processing=processing,
            acquisition_metadata=SimpleNamespace(
                enabled=scan_defaults is not None,
                source="yaml_inline",
                fields=[],
                defaults=scan_defaults or {},
            ),
            phase_contrast=SimpleNamespace(enabled=False),
            dataset_type="m4raw",
            quantitative=SimpleNamespace(
                input_holds="magnitude",
                enabled=False, input_source=None, target_maps=[], input_maps=[]
            ),
        ),
        undersampling=None
        if acceleration is None
        else SimpleNamespace(
            base_acceleration=acceleration, sampling_pattern=None, center_fraction=0.08
        ),
        workflow=None if regime is None else SimpleNamespace(regime=SimpleNamespace(value=regime)),
        validation=SimpleNamespace(
            scoring=SimpleNamespace(output_transform=output_transform, compute=["mae"])
        ),
        losses=SimpleNamespace(
            image_losses=[SimpleNamespace(name="l1")],
            kspace_losses=[],
            complex_losses=[],
            latent_losses=[],
        ),
    )


def test_a_complete_arm_has_no_defect() -> None:
    assert crc.classical_recon_defects(_settings(), META) == []


@pytest.mark.parametrize(
    ("planted", "key"),
    [
        ({"maps_root": None}, "data.coil_maps_root"),
        ({"transforms": ()}, "data.processing.transforms"),
        ({"log_scaling": True}, "data.processing.enable_log_scaling"),
        ({"regime": "mri_spectroscopy"}, "workflow.regime"),
        ({"output_transform": None}, "validation.scoring.output_transform"),
    ],
)
def test_planted_each_rule_turns_red(planted: dict, key: str) -> None:
    assert [k for k, _ in crc.classical_recon_defects(_settings(**planted), META)] == [key]


def test_the_espirit_transform_also_provides_maps() -> None:
    settings = _settings(
        maps_root=None, transforms=("espirit_sensitivity", "complementary_rep_masking")
    )
    assert crc.classical_recon_defects(settings, META) == []


def test_the_loader_mask_needs_a_declared_trajectory() -> None:
    """``undersampling`` alone builds no mask: the loader masks only on ``data.trajectory``."""
    planted = _settings(transforms=(), acceleration=2.0)
    assert [k for k, _ in crc.classical_recon_defects(planted, META)] == [
        "data.processing.transforms"
    ]
    masked = _settings(transforms=(), acceleration=2.0, trajectory="cartesian")
    assert crc.classical_recon_defects(masked, META) == []


@pytest.mark.parametrize(
    ("array", "key"),
    [("te", "data.acquisition_metadata"), ("venc", "data.phase_contrast"), ("b_values", "b_value")],
)
def test_planted_an_array_its_owner_does_not_declare(array: str, key: str) -> None:
    meta = {**META, "arrays": {array: {"required": True}}}
    [(found, message)] = crc.classical_recon_defects(_settings(), meta)
    assert key in found and repr(array) in message


def test_a_declared_echo_time_meets_the_array_rule() -> None:
    meta = {**META, "arrays": {"te": {"required": True}}}
    assert crc.classical_recon_defects(_settings(scan_defaults={"TE": [1.0, 2.0]}), meta) == []


_FIT = {
    **META,
    "required": [],
    "workflows": ["mri_structural"],
    "task": "parameter_mapping",
    "coupled": ["echo"],
    "input_domain": "image",
    "output_domain": "image",
    "outputs": [("t2", "float32", "ms"), ("valid", "float32", "ratio")],
    "needs_phase": "none",
    "magnitude_when": None,
}


def _quantitative(targets: tuple[str, ...] = ("t2",), dataset: str = "quantitative"):
    settings = _settings(output_transform=None)
    settings.model.out_channels = len(targets)
    settings.data.dataset_type = dataset
    settings.data.quantitative = SimpleNamespace(
        input_holds="magnitude",
        enabled=True, input_source="contrasts", target_maps=list(targets), input_maps=[]
    )
    return settings


def test_an_echo_series_loader_meets_the_axis_rule(monkeypatch) -> None:
    monkeypatch.setattr(domain_inference, "loader_serves_kspace", lambda settings: False)
    assert crc.classical_recon_defects(_quantitative(), _FIT) == []


@pytest.mark.parametrize(
    ("meta", "settings", "says"),
    [
        (_FIT, _quantitative(dataset="m4raw"), "set data.dataset_type: quantitative"),
        ({**_FIT, "coupled": ["transient"]}, _quantitative(), "'transient'"),
        (
            {**_FIT, "input_domain": "coil_images", "coupled": ["saturation"]},
            _quantitative(),
            "no loader delivers",
        ),
        ({**_FIT, "input_domain": "coil_images"}, _quantitative(), "input_holds: complex"),
    ],
)
def test_planted_a_coupled_axis_no_loader_delivers(meta, settings, says) -> None:
    defects = crc.classical_recon_defects(settings, meta)
    assert [k for k, _ in defects] == ["data.dataset_type"] and says in defects[0][1]


def test_an_object_mask_method_is_not_told_to_add_a_masking_transform() -> None:
    solvers = pytest.importorskip("spectramr_io.solvers")
    meta = solvers.solver_meta("pc_background")
    keys = [k for k, _ in crc.classical_recon_defects(_settings(transforms=()), meta)]
    assert "data.processing.transforms" not in keys


def test_planted_a_target_map_the_method_does_not_return(monkeypatch) -> None:
    monkeypatch.setattr(domain_inference, "loader_serves_kspace", lambda settings: False)
    [(key, message)] = crc.classical_recon_defects(_quantitative(targets=("pd",)), _FIT)
    assert key == "data.quantitative.target_maps" and "pd" in message


def test_planted_a_domain_nothing_scores() -> None:
    defects = dict(crc.classical_recon_defects(_settings(), {**META, "output_domain": "sinogram"}))
    assert "cannot score" in defects["model.model_kwargs.method"]


def test_planted_a_fit_with_no_target_map_named(monkeypatch) -> None:
    monkeypatch.setattr(domain_inference, "loader_serves_kspace", lambda settings: False)
    [(key, message)] = crc.classical_recon_defects(_quantitative(targets=()), _FIT)
    assert key == "data.quantitative.target_maps" and "t2" in message


def test_planted_a_kspace_method_on_an_image_loader(monkeypatch) -> None:
    monkeypatch.setattr(domain_inference, "loader_serves_kspace", lambda settings: False)
    [(key, message)] = crc.classical_recon_defects(_settings(), META)
    assert key == "data.dataset_type" and "images" in message


def test_planted_a_kspace_method_scored_as_an_image_one() -> None:
    meta = {**META, "output_domain": "kspace"}
    planted = _settings(output_transform="ifft_target_magnitude")
    planted.model.out_channels = 8
    assert [k for k, _ in crc.classical_recon_defects(planted, meta)] == [
        "validation.scoring.output_transform"
    ]
    scored = _settings(output_transform="ifft_magnitude")
    scored.model.out_channels = 8
    assert crc.classical_recon_defects(scored, meta) == []


def _loader_masked(pattern: str | None = None) -> SimpleNamespace:
    settings = _settings(transforms=(), trajectory="cartesian", acceleration=4.0)
    settings.undersampling.sampling_pattern = pattern
    return settings


@pytest.mark.parametrize("pattern", [None, "variable_density_1d", "sle_kappa"])
def test_planted_an_interpolation_kernel_on_irregular_lines(pattern: str | None) -> None:
    meta = {**META, "sampling": "lattice_with_calibration"}
    [(key, message)] = crc.classical_recon_defects(_loader_masked(pattern), meta)
    assert key == "undersampling.sampling_pattern" and "regular line lattice" in message
    assert crc.classical_recon_defects(_loader_masked("equispaced"), meta) == []


def test_planted_a_compressed_sensing_method_on_a_lattice() -> None:
    meta = {**META, "sampling": "incoherent"}
    assert crc.classical_recon_defects(_loader_masked(), meta) == []
    [(key, message)] = crc.classical_recon_defects(_loader_masked("equispaced"), meta)
    assert key == "undersampling.sampling_pattern" and "incoherent" in message


def _rep_masked(pattern: str | None) -> SimpleNamespace:
    settings = _settings()
    # ``equispaced`` draws no lines, so the default ``independent`` mode is refused.
    kwargs = {"mode": "same"} | ({} if pattern is None else {"pattern": pattern})
    settings.data.processing.transforms[0].kwargs = kwargs
    return settings


@pytest.mark.parametrize("pattern", [None, "cartesian_1d", "poisson_disk", "radial"])
def test_planted_an_interpolation_kernel_on_an_irregular_repetition_mask(
    pattern: str | None,
) -> None:
    meta = {**META, "sampling": "lattice_with_calibration"}
    [(key, message)] = crc.classical_recon_defects(_rep_masked(pattern), meta)
    assert key.endswith("[complementary_rep_masking].pattern")
    assert "regular line lattice" in message
    assert crc.classical_recon_defects(_rep_masked("equispaced"), meta) == []


def test_planted_a_compressed_sensing_method_on_a_repetition_lattice() -> None:
    meta = {**META, "sampling": "incoherent"}
    assert crc.classical_recon_defects(_rep_masked("poisson_disk"), meta) == []
    [(key, message)] = crc.classical_recon_defects(_rep_masked("equispaced"), meta)
    assert key.endswith("[complementary_rep_masking].pattern") and "incoherent" in message


_GRAPPA = {
    **META,
    "name": "grappa",
    "required": ["mask"],
    "sampling": "lattice_with_calibration",
    "output_domain": "kspace",
    "outputs": [("kspace", "complex64", "as_input")],
    "quality": [("reduction_over_coils", "<=", 1.0, "raise", "doc")],
}


def _grappa_arm(acceleration: float = 2.0, center_fraction: float = 0.08) -> SimpleNamespace:
    settings = _settings(output_transform="ifft_magnitude")
    kwargs = {
        "mode": "same",
        "pattern": "equispaced",
        "acceleration": acceleration,
        "center_fraction": center_fraction,
    }
    entry = SimpleNamespace(name="complementary_rep_masking", kwargs=kwargs)
    settings.data.processing.transforms = [entry]
    settings.model.out_channels = 8
    return settings


def test_a_grappa_arm_on_lattice_lines_has_no_defect() -> None:
    assert crc.classical_recon_defects(_grappa_arm(), _GRAPPA) == []


@pytest.mark.parametrize(
    ("settings", "key", "says"),
    [
        (_grappa_arm(center_fraction=0.0), ".center_fraction", "leaves none"),
        (_grappa_arm(acceleration=8.0), ".acceleration", "R = 8 on 4 coils"),
    ],
)
def test_planted_a_grappa_arm_that_cannot_run(settings, key, says) -> None:
    [(found, message)] = crc.classical_recon_defects(settings, _GRAPPA)
    assert found.endswith(key) and says in message


def test_planted_a_kspace_method_with_two_output_channels() -> None:
    settings = _grappa_arm()
    settings.model.out_channels = 2
    [(key, message)] = crc.classical_recon_defects(settings, _GRAPPA)
    assert key == "model.out_channels" and "out_channels: 8" in message


def test_planted_a_radial_trajectory_draws_no_line_mask() -> None:
    settings = _settings(transforms=(), trajectory="radial", acceleration=4.0)
    [(key, message)] = crc.classical_recon_defects(settings, {**META, "required": ["mask"]})
    assert key == "data.processing.transforms" and "nothing here undersamples" in message


def test_planted_a_sampling_value_no_rule_answers_raises() -> None:
    with pytest.raises(ValueError, match="unhandled sampling 'spiral'"):
        crc.classical_recon_defects(_grappa_arm(), {**_GRAPPA, "sampling": "spiral"})


def test_every_sampling_value_a_solver_row_declares_is_answered() -> None:
    solvers = pytest.importorskip("spectramr_io.solvers", reason="no `solvers` in spectramr_io")
    rows = {solvers.solver_meta(n)["sampling"] for n in solvers.list_solvers()}
    assert rows <= set(SAMPLINGS)


def test_planted_a_mask_the_transform_refuses_is_a_defect() -> None:
    settings = _grappa_arm()
    settings.data.processing.transforms[0].kwargs["mode"] = "sideways"
    [(key, message)] = crc.classical_recon_defects(settings, _GRAPPA)
    assert key.endswith("[complementary_rep_masking]") and "sideways" in message
