import torch
import torch.nn as nn

from spectramr.data.index.physics_registry import get_physics_vector
from spectramr.models.generators.disentangled_mri import DisentangledMRI


class TestPhysicsRegistry:
    def test_registry_values(self):
        # Check standard 64mT T1w
        # get_physics_vector returns [TR, TE, TI, B0, b_value, flip] — 6 elements
        vec = get_physics_vector("sub-01_acq-64mT_T1w.nii.gz")
        assert vec.shape == (6,)
        # TR, TE, TI, B0 should be non-zero for T1w
        assert torch.all(vec[:4] > 0)
        # b_value=0 for non-DWI sequences
        assert vec[4] == 0.0
        # flip angle is non-zero (90 deg -> normalized 1.0)
        assert vec[5] > 0
        # Check TR normalization (880 / 11000 approx 0.08)
        assert 0.0 < vec[0] < 0.2

    def test_registry_dwi(self):
        # Check 64mT DWI (heuristic: '64mT' + 'dwi')
        vec = get_physics_vector("sub-01_acq-64mT_dwi.nii.gz")
        assert vec.shape == (6,)
        # For DWI all 6 params are non-zero (b_value=900 s/mm² -> normalized 0.9)
        assert torch.all(vec > 0)
        # TR=1000, TE=76, TI=100, B0=0.064
        # Just check it's not zero and looks different from T1
        assert vec[0] > 0
        assert vec[3] < 0.1  # Low field

    def test_unknown_file(self):
        vec = get_physics_vector("unknown_file.nii.gz")
        assert vec.shape == (6,)
        assert torch.all(vec == 0)


class TestDisentangledMRI:
    def test_bloch_regressor_init(self):
        model = DisentangledMRI(in_channels=1, out_channels=1, dim=8, style_dim=4)
        assert hasattr(model, "bloch_regressor")
        assert isinstance(model.bloch_regressor, nn.Module)

    def test_predict_physics(self):
        model = DisentangledMRI(in_channels=1, out_channels=1, dim=8, style_dim=4)
        style = torch.randn(2, 4)  # [B, style_dim]
        physics = model.predict_physics(style)
        assert physics.shape == (2, 4)
        assert torch.all(physics >= 0) and torch.all(physics <= 1)  # Sigmoid output
