"""Dataset wrapper that attaches the SFC/conformal/fMRI/MRF batch keys through
``spectramr_io.SfcKeysCore``.

Wraps a dataset whenever any of the ``data.expose_*`` flags is set. After the inner ``__getitem__`` the core attaches, in place:

- ``conformal_jacobian``: an existing tensor is kept, else ``_conformal_jacobian_override`` is
  assigned; with neither it raises, because an identity Jacobian would silently turn the
  conformal data-consistency projection into the plain one.
- ``cortex_flatten_grid``: ``_cortex_flatten_grid_override``, else an identity ``(B, 64, 64, 2)``
  grid in ``[-1, 1]`` in the reference tensor's dtype and device.
- ``design_matrix``: ``_design_matrix_override``, else a ``(B, glm_design_n_timepoints)``
  regressor with every eighth TR active.
- ``scanner_id`` / ``site_id``: int64 stable (blake2b) hashes of per-sample ``scanner``/``vendor``
  or ``site``/``site_id`` labels, else 0; an existing tensor is kept.
- ``field_strength``: per-sample values, else ``field_strength_default``, else left absent.

The reference tensor is the first of ``image``/``input``/``target``. An unknown option raises.
"""

from __future__ import annotations

from typing import Any

from torch.utils.data import Dataset

from spectramr.core import native_extension
from spectramr.data.volume_map import ForwardsVolumeMap


class SFCConformalFMRIKeysWrapper(ForwardsVolumeMap, Dataset):
    """Wrap a base dataset so every dict sample gets the declared SFC/fMRI/MRF keys."""

    def __init__(
        self,
        inner: Dataset,
        *,
        expose_conformal_jacobian: bool = False,
        expose_cortex_flatten_grid: bool = False,
        expose_glm_design_matrix: bool = False,
        expose_scanner_id: bool = False,
        expose_site_id: bool = False,
        expose_field_strength: bool = False,
        field_strength_default: float | None = None,
        glm_design_n_timepoints: int = 32,
    ) -> None:
        super().__init__()
        self.inner = inner
        native = native_extension.extension_for("data.expose_* keys", ("SfcKeysCore",))
        self._keys = native.SfcKeysCore(
            conformal_jacobian=expose_conformal_jacobian,
            cortex_flatten_grid=expose_cortex_flatten_grid,
            glm_design_matrix=expose_glm_design_matrix,
            scanner_id=expose_scanner_id,
            site_id=expose_site_id,
            field_strength=expose_field_strength,
            field_strength_default=field_strength_default,
            glm_design_n_timepoints=glm_design_n_timepoints,
        )

    def __len__(self) -> int:
        return len(self.inner)  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.inner[idx]
        if not isinstance(sample, dict):
            # Tuple-returning datasets carry no keys to attach; a strategy that needs one raises.
            return sample
        return self._keys(sample)


__all__ = ["SFCConformalFMRIKeysWrapper"]
