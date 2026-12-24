import torch

import spectramr.data.plane as tio
from spectramr.data.plane.project.realistic_degradations import RandomB0Distortion
import pytest

pytestmark = pytest.mark.usefixtures("plane_draws")




def test_random_b0_distortion_tio():
    """Test TorchIO wrapper."""
    # Create subject
    image_data = torch.rand(1, 32, 32, 1)  # [C, W, H, D] for TIO?
    # TIO standard is (C, W, H, D).
    # Let's use 3D
    image_data = torch.rand(1, 32, 32, 32)
    image = tio.ScalarImage(tensor=image_data)
    subject = tio.Subject(input=image)

    transform = RandomB0Distortion(max_displacement=2.0, p=1.0)

    transformed = transform(subject)

    assert "input" in transformed
    out_data = transformed["input"].data

    assert out_data.shape == image_data.shape
    assert not torch.allclose(
        out_data, image_data
    ), "Output should be distorted with p=1.0"
