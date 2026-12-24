"""Image rendering stage of the validation TensorBoard logging."""

import torch


def render_images(
    self, federated_target_channel_start, is_image_domain, max_images, predictions, targets
):
    def _ensure_4d(t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 2:
            return t.unsqueeze(0).unsqueeze(0)
        if t.dim() == 3:
            return t.unsqueeze(1)
        return t

    def to_magnitude(t):
        """Reduce a possibly-multi-channel image-domain tensor to a
        single-channel magnitude.

        Channel-RSS only — we do NOT pair adjacent channels as
        (R, I) here because paired-modality data (ULF/HF, T1/T2)
        also has even channel count and the previous heuristic
        produced the experiment_11 doubled-brain regression and
        the "ULF doubled and odd" symptom. For genuine
        real-stacked complex tensors, channel-RSS gives the same
        result as per-coil-magnitude+RSS (see proof in
        ``debug_snapshot._render_image_preview``).
        """
        if torch.is_complex(t):
            return torch.abs(t)
        if t.dim() >= 4 and t.shape[1] > 1:
            return torch.sqrt((t**2).sum(dim=1, keepdim=True) + 1e-8)
        return t

    def _reduce_to_single_channel(t):
        """Ensure tensor has only 1 channel for image saving (PIL limitation)."""
        if t.dim() < 4:
            return t
        # t shape: (B, C, H, W)
        if t.shape[1] == 1:
            return t  # Already single channel
        elif t.shape[1] == 3:
            return t  # RGB, supported
        else:
            # Multi-channel: RSS combine (root-sum-of-squares)
            # This is correct for multi-coil magnitude images
            # (B, C, H, W) -> (B, 1, H, W)
            return torch.sqrt(torch.sum(t**2, dim=1, keepdim=True) + 1e-8)

    def kspace_to_image(ksp, already_image=False):
        """Convert k-space to image domain for visualization.

        Handles multi-coil real-stacked format [B, 2*C_coils, H, W]
        by pairing channels as complex, applying per-coil iFFT, then RSS.
        """
        if already_image:
            # F14 (2026-05-17 round 7): even on the
            # ``already_image=True`` branch, refuse to render a
            # k-space-shaped tensor as a magnitude image. The
            # caller may have misclassified the domain (see
            # ``_log_validation_images_to_tensorboard`` upstream);
            # silently letting a complex / even-channel real
            # tensor through produces the DC-spike "white spot
            # in the middle" artifact on saved fake_images PNGs.
            looks_like_kspace = torch.is_complex(ksp) or (
                ksp.dim() in (4, 5) and ksp.shape[1] >= 2 and ksp.shape[1] % 2 == 0
            )
            if looks_like_kspace:
                raise ValueError(
                    f"[DiffusionValidation.kspace_to_image] "
                    f"already_image=True but tensor shape="
                    f"{tuple(ksp.shape)} (dtype={ksp.dtype}, "
                    f"is_complex={torch.is_complex(ksp)}) looks "
                    f"like k-space (complex or even-channel "
                    f"real-stacked). Rendering this as magnitude "
                    f"produces the DC-spike artifact. Fix the "
                    f"upstream domain inference in "
                    f"``_log_validation_images_to_tensorboard``. "
                    f"See TODO/audit/smoke_audit_20260516.md §F14."
                )
            return to_magnitude(ksp)
        try:
            from spectramr.infrastructure.physics.fft_ops import ifft2c

            # NOTE: inverse log-scaling is already applied upstream in
            # _compute_validation_metrics before data reaches this function.

            if torch.is_complex(ksp):
                img = ifft2c(ksp)
                return torch.abs(img)

            # Multi-coil real-stacked: [B, 2*C_coils, H, W]
            # Pair channels as complex, per-coil iFFT, then RSS
            if ksp.dim() == 4 and ksp.shape[1] >= 2 and ksp.shape[1] % 2 == 0:
                c = ksp.shape[1]
                coil_images = []
                for i in range(0, c, 2):
                    ksp_complex = torch.complex(ksp[:, i], ksp[:, i + 1])
                    img_complex = ifft2c(ksp_complex)
                    coil_images.append(torch.abs(img_complex).unsqueeze(1))
                # RSS combine all coils → [B, 1, H, W]
                coil_stack = torch.cat(coil_images, dim=1)
                rss = torch.sqrt(torch.sum(coil_stack**2, dim=1, keepdim=True) + 1e-8)
                return rss

            return ksp
        except Exception as e:
            # F14 (2026-05-17 round 7): re-raise instead of
            # falling back to ``to_magnitude(ksp)``. The fallback
            # rendered raw k-space magnitude (DC spike at center)
            # as the "image", masking the actual IFFT failure and
            # producing the misleading "white spot in the middle"
            # PNGs. CLAUDE.md #9: silent fallbacks forbidden.
            self.logging_service.log_error(
                f"[DiffusionValidation.kspace_to_image] IFFT "
                f"failed: {e}. Refusing silent magnitude "
                f"fallback (DC-spike artifact). shape="
                f"{ksp.shape}, dtype={ksp.dtype}. See "
                f"TODO/audit/smoke_audit_20260516.md §F14."
            )
            raise

    images_dict = {}

    # Defensive complex→magnitude conversion ONLY for image-domain
    # data. For k-space tensors we must keep complex so kspace_to_image
    # can apply a centred IFFT; otherwise an .abs() on complex k-space
    # strips phase and the downstream "real-stacked even-channel"
    # branch pairs magnitudes as real/imag → garbage reconstruction
    # (the experiment_11 doubled-brain + k-space-superposition bug).
    #
    # F5a (2026-05-21 smoke audit): even within ``is_image_domain``,
    # refuse to ``.abs()`` a multi-coil complex tensor. For diffusion
    # YAMLs with ``data.coil_processing_mode='none'`` the target
    # tensor reaches this branch as complex multi-coil k-space (the
    # data builder didn't combine coils), and the unconditional
    # ``.abs()`` here was stripping phase. The Hermitian-symmetric
    # magnitude that resulted produced centro-symmetric (doubled-
    # brain) validation images in 80 / 103 experiments — see
    # TODO/audit/smoke_audit_20260521.md §F5a.
    #
    # Guard: ``.abs()`` only when the tensor is *plausibly* a single-
    # coil complex image (channel count ≤ 2). Multi-coil complex
    # falls through to ``kspace_to_image`` which pairs (R, I) as
    # complex, per-coil IFFTs, and RSS-combines — the right path.
    if is_image_domain:
        if torch.is_complex(predictions):
            if predictions.dim() < 4 or predictions.shape[1] <= 2:
                predictions = predictions.abs()
            else:
                # Multi-coil complex image — leave complex; the
                # mixin's kspace_to_image handles per-coil
                # magnitude + RSS without the phase-strip bug.
                self.logging_service.log_info(
                    f"[DiffusionValidation] F5a: preserving "
                    f"complex multi-coil predictions "
                    f"(shape={tuple(predictions.shape)}); skipping "
                    f"the unconditional .abs() that stripped phase."
                )
        if torch.is_complex(targets):
            if targets.dim() < 4 or targets.shape[1] <= 2:
                targets = targets.abs()
            else:
                self.logging_service.log_info(
                    f"[DiffusionValidation] F5a: preserving "
                    f"complex multi-coil targets "
                    f"(shape={tuple(targets.shape)}); skipping "
                    f"the unconditional .abs() that stripped phase."
                )

    # Federated cross-contrast slice: when the dataset stacked
    # [source_contrast, target_contrast] along the channel axis (M4Raw
    # in cross-contrast mode emits a 16-channel tensor = 8 source + 8
    # target), the user expects to *see* the target-contrast
    # reconstruction, not a T1+T2 RSS-mix. The dataset publishes the
    # boundary as ``federated_target_channel_start`` in the subject
    # metadata; the validation step forwards it here so we slice both
    # prediction and target tensors before kspace_to_image — the RSS
    # then only mixes coils within one contrast.
    fed_start = self._resolve_federated_target_start(
        federated_target_channel_start,
        predictions,
        targets,
    )
    if fed_start is not None:
        self.logging_service.log_info(
            f"[DiffusionValidation] Federated split active — slicing "
            f"channels [{fed_start}:] of both prediction and target "
            f"tensors (was shape {tuple(predictions.shape)})."
        )
        predictions = predictions[:, fed_start:, ...]
        targets = targets[:, fed_start:, ...]

    pred_img = kspace_to_image(predictions, already_image=is_image_domain)
    # kspace_to_image already returns magnitude — do NOT re-apply to_magnitude
    # as it would treat even-channel images as complex pairs (RSS combine)
    pred_mag = _ensure_4d(pred_img)
    pred_mag = _reduce_to_single_channel(pred_mag)
    images_dict["val/predictions"] = pred_mag[:max_images]

    target_img = kspace_to_image(targets, already_image=is_image_domain)
    # kspace_to_image already returns magnitude — do NOT re-apply to_magnitude
    target_mag = _ensure_4d(target_img)
    target_mag = _reduce_to_single_channel(target_mag)
    images_dict["val/targets"] = target_mag[:max_images]
    return (
        _ensure_4d,
        _reduce_to_single_channel,
        images_dict,
        kspace_to_image,
        pred_mag,
        target_mag,
        to_magnitude,
    )
