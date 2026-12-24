from unittest.mock import patch

import numpy as np
import pytest
import torch

from spectramr.data.io_strategies import (
    AutoDetectStrategy,
    DicomStrategy,
    FastMRIH5Strategy,
    IOStrategyFactory,
    NiftiStrategy,
)

# ==============================================================================
# Regular Behavior (Happy Path) & Integration
# ==============================================================================


def _save_nifti(tmp_path, data: np.ndarray, name: str) -> str:
    from tests.utils import nifti_fixture as nii
    path = str(tmp_path / name)
    nii.save(nii.Nifti1Image(data, np.eye(4)), path)
    return path


def test_nifti_strategy_regular(tmp_path):
    """Test loading a NIfTI volume slice."""
    # A standard 3D NIfTI (W, H, D) on disk; the strategy reads it through the reader facade.
    path = _save_nifti(tmp_path, np.ones((20, 20, 10), np.float32), "mock_brain.nii.gz")

    strategy = NiftiStrategy()
    result = strategy.load(path)

    assert "data" in result
    assert "affine" in result

    tensor = result["data"]
    # Since it was 3D (W, H, D) it gets unsqueezed to (1, W, H, D)
    assert tensor.shape == (1, 20, 20, 10)
    assert torch.all(tensor == 1.0)
    assert np.array_equal(result["affine"], np.eye(4))


# ==============================================================================
# Edge Cases & Special Handling
# ==============================================================================


@patch("pathlib.Path.is_dir")
@patch("pathlib.Path.is_file")
def test_dicom_strategy_not_found(mock_is_file, mock_is_dir):
    mock_is_file.return_value = False
    mock_is_dir.return_value = False

    strategy = DicomStrategy()
    with pytest.raises(FileNotFoundError, match="DICOM path not found"):
        strategy.load("ghost_dir")


@patch.object(FastMRIH5Strategy, "load")
@patch.object(NiftiStrategy, "load")
@patch.object(DicomStrategy, "load")
def test_auto_detect_strategy_routing(mock_dicom, mock_nifti, mock_fastmri):
    """Ensure AutoDetect routes to the right strategy based on extension."""
    strategy = AutoDetectStrategy()

    strategy.load("file.h5")
    mock_fastmri.assert_called_once()

    strategy.load("file.nii.gz")
    mock_nifti.assert_called_once()

    strategy.load("file.dcm")
    mock_dicom.assert_called_once()

    # An unrecognised extension raises (no silent NIfTI fallback — pitfall #9/#10).
    with pytest.raises(ValueError, match=r"(?i)unrecognised|unknown"):
        strategy.load("file.unknown")
    assert mock_nifti.call_count == 1  # not re-routed to NIfTI


def test_io_strategy_factory_registry():
    """Test retrieving known strategies and unknown handling."""
    strat = IOStrategyFactory.get("fastmri")
    assert isinstance(strat, FastMRIH5Strategy)

    strat = IOStrategyFactory.get("nifti")
    assert isinstance(strat, NiftiStrategy)

    with pytest.raises(ValueError, match="Unknown IO Strategy"):
        IOStrategyFactory.get("magic_format")


# ==============================================================================
# Gradient Flow Audit (CRITICAL)
# ==============================================================================


def test_gradient_flow_audit_io_loads_detached(tmp_path):
    """
    Ensure that tensors coming off disk strictly NEVER have requires_grad=True.
    Data loaders should produce detached tensors.
    """
    data = np.random.rand(10, 10, 10).astype(np.float32)
    path = _save_nifti(tmp_path, data, "mock_brain_grad_audit.nii.gz")

    strategy = NiftiStrategy()
    result = strategy.load(path)

    tensor = result["data"]

    # Tensors loaded from IO strategies MUST NOT have gradients natively
    assert tensor.requires_grad is False
    assert tensor.grad_fn is None
