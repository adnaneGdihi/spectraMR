"""What stays a property of the SCAN when a record becomes one slice (#2673).

Two quantities the group route computed over a whole volume:

* the self-calibrated ``Sigma_n`` (n2n arm E, the self-calibrated SSDU arm and
  the validation-time recorruption): a receive-chain property, fitted on the
  scan's central slices. A slice record must still fit those slices, read once
  per scan and cached, not the one slice it was handed -- that would be a
  different estimator per slice and per worker, and an air slice's on an edge.
* the k-space scale: one robust quantile per subject, so per volume on the
  group route and per slice on this one. Validation and prediction follow the
  same flag, so the three agree by construction; the change of definition is
  measured here and is the owner decision named in the PR.
"""

from __future__ import annotations

import torch

from spectramr.data.m4raw.reads import sigma_fit_window
from spectramr.data.plane.project.normalization import KSpaceNormalizationTransform
from tests.fixtures import m4raw_slice_volumes as vols


def test_the_fit_window_is_the_central_pair() -> None:
    assert list(sigma_fit_window(18)) == [8, 9]
    assert list(sigma_fit_window(vols.SLICES)) == [2, 3]
    assert list(sigma_fit_window(1)) == [0]


# --- the k-space scale: per volume on groups, per slice on records ---------------


def _norm() -> KSpaceNormalizationTransform:
    """The n2n arms' declaration: image-domain p99, measured on the input."""
    return KSpaceNormalizationTransform(
        percentile=0.99, scale_domain="image", scale_reference="input"
    )


def _predict_scales(input_volume: torch.Tensor, per_slice: bool) -> torch.Tensor:
    """The spec's scale of ``(S, C, H, W)`` input, one per slice or one per volume.

    Predict takes its scale from this loader chain (``run_infer_through_director``), so
    this is the definition the loader routes must agree with.
    """
    spec = _norm().spec
    if per_slice:
        return torch.stack(
            [spec.compute_scale(v[None], channel_dim=1, reference="input") for v in input_volume]
        ).reshape(-1)
    scale = spec.compute_scale(input_volume, channel_dim=1, reference="input")
    return scale.reshape(1).expand(len(input_volume))
