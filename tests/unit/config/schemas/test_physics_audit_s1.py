"""The PINN cap and the concomitant geometry are declared fields, not dropped keys (B9-6, B6-5)."""

from spectramr.config.schemas.physics import ConcomitantFieldConfig, PINNConfig


def test_pinn_lambda_pde_max_is_a_field_defaulting_to_none():
    assert PINNConfig().lambda_pde_max is None
    assert PINNConfig(lambda_pde_max=5.0).lambda_pde_max == 5.0


def test_concomitant_geometry_is_declared():
    cfg = ConcomitantFieldConfig(voxel_size_mm=(2.0, 2.0, 5.0), readout_time_s=2e-3)
    assert cfg.voxel_size_mm == (2.0, 2.0, 5.0)
    assert cfg.readout_time_s == 2e-3
    assert ConcomitantFieldConfig().voxel_size_mm == (1.0, 1.0, 1.0)
