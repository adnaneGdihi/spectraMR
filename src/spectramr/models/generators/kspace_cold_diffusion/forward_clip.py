"""``KSpaceColdDiffusionGenerator.forward`` stage: clip_and_return."""

import logging

logger = logging.getLogger(__name__)


def clip_and_return(self, return_pre_dc, generator_dc, dc_support, kwargs, x_out, x_pre_dc):

    # [SCALE CONTROL] A radial, phase-preserving cap at ``ratio x`` the measured reference, in
    # physical units even under log1p (#1281), applied only where the measured k-space is passed
    # (training). The bounded reverse loops apply ``reverse_clip_ratio`` instead; ``additive`` bounds nothing (#2428).
    if self._output_kspace_clip_ratio is not None and generator_dc:
        _measured = kwargs.get("kspace_measured")
        # A genuine 5-D volume restores x_out to [B, C, H, W, D] while kspace_measured stays
        # [B*D, C, H, W]; the per-sample ceiling cannot broadcast, so the declared bound refuses.
        if _measured is not None and _measured.shape[0] != x_out.shape[0]:
            raise ValueError(
                f"output_kspace_clip_ratio is declared but the measurement batch "
                f"{tuple(_measured.shape)} does not match the prediction {tuple(x_out.shape)}, "
                "so the per-sample ceiling cannot apply. Flatten the measurement the same way."
            )
        if _measured is not None:
            from spectramr.models.diffusion.kspace_process import (
                apply_ceiling_ratio,
                band_local_magnitude_ceiling,
                ceiling_binding_stats,
                clamp_to_magnitude_ceiling,
                measured_write_ceiling,
                paired_magnitude,
            )

            if self._clip_reference == "band_local":
                _ceil = band_local_magnitude_ceiling(
                    _measured,
                    self._output_kspace_clip_ratio,
                    log_scaled=self._kspace_log_scaled,
                )
            else:
                # TRUE complex modulus: ``_measured`` is the same interleaved
                # Re/Im tensor this method slices with [:, 0::2] / [:, 1::2]
                # ~75 lines above, so reading it elementwise here was an
                # internal inconsistency as well as a physics error (#1281).
                _mag = paired_magnitude(_measured)
                _mdims = tuple(range(1, _mag.dim()))
                _ref = _mag.amax(dim=_mdims, keepdim=True).clamp_min(1e-8)
                _ref = _ref.reshape(_ref.shape[0], *([1] * (x_out.dim() - 1)))
                _ceil = apply_ceiling_ratio(
                    _ref, self._output_kspace_clip_ratio, self._kspace_log_scaled
                )
            if dc_support is not None and dc_support[1].dim() == x_out.dim():
                _dc_measured, _dc_mask = dc_support
                _ceil = measured_write_ceiling(
                    _ceil,
                    _dc_measured,
                    _dc_mask.amax(dim=1, keepdim=True) > 0,
                    str(self._dc_method),
                )
            if self.training:
                self.last_clip_stats = ceiling_binding_stats(x_out, _ceil)
            x_out = clamp_to_magnitude_ceiling(x_out, _ceil, 1e-8)

    # We no longer handle inverse scaling here. The model output is strictly what the backbone proposes.
    # Inverse scaling is done independently (if needed) at the pipeline level.
    if self.training or return_pre_dc:
        # 2nd element = pre-DC prediction (was None) for OPT-IN pre-DC
        # fidelity supervision; consumers that only read [0] are unaffected.
        #
        # ``return_pre_dc`` opens the same door in eval. The alternative --
        # flipping the module to ``.train()`` for a probe -- would update
        # BatchNorm running statistics from validation data and corrupt the
        # model being measured, so the flag exists precisely to avoid it.
        return x_out, x_pre_dc
    else:
        return x_out
