"""Loader width derivation + adapter fold."""


class ChannelDerivationSupport:
    """Loader width derivation + adapter fold."""

    # dataset_type values whose loaders materialise the image-domain key
    # (not the `kspace` key). _apply_coil_processing's RSS / SVD branches
    # then take the is_kspace=False path, which collapses to 1 channel.
    #
    # Every dataset here whose signal domain is {"image"} in the SSOT
    # (data.dataset_type_domains.DATASET_TYPE_SIGNAL_DOMAINS) must also appear
    # there, or the two tables disagree about the same dataset. `pde_synthetic` /
    # `synthetic` are image-KEY-loading but not MR signals, so they are here but
    # NOT in the signal-domain SSOT. The overlap is pinned by
    # tests/unit/infrastructure/validation/test_workflow_dataset_signal_domain.py.
    _IMAGE_DOMAIN_DATASET_TYPES: frozenset[str] = frozenset(
        {
            "image",
            "nifti",
            "nifti_paired",
            "dicom",
            "contrast_aware_paired",
            # MRIxFields2026 is magnitude-only [0, 1] MNI images. It materialises the
            # image key, so RSS/SVD must take the 1-channel path — omitting it made
            # _derive_expected_channels return 2 (real+imag) for magnitude data,
            # mis-aligning the channel check for every mrixfields arm under rss.
            "mrixfields",
            # `pde_synthetic` produces 1-channel real-valued spatial
            # tensors directly (no coils, no Fourier domain) — treat as
            # image-domain so the channel-alignment check stays correct.
            "pde_synthetic",
            # Smoke-test synthetic also lives in image space.
            "synthetic",
        }
    )

    @classmethod
    def _is_image_domain_dataset(cls, dataset_type: str | None) -> bool:
        """Return True if `dataset_type` loads image-space tensors."""
        if not dataset_type:
            return False
        return dataset_type in cls._IMAGE_DOMAIN_DATASET_TYPES

    @classmethod
    def _derive_expected_channels(
        cls,
        coil_mode: str,
        dataset_type: str,
        num_virtual_coils: int | None,
        in_channels: int,
        stacked_combine: str = "joint",
    ) -> tuple[int | None, str]:
        """Compute the expected channel count from data-pipeline config.

        Returns (expected, reason). `expected is None` means the count
        cannot be derived without inspecting actual data — caller should
        emit an info-severity result rather than guess.
        """
        if dataset_type == "synthetic":
            return None, "dataset_type='synthetic' — skipping strict channel check"

        if coil_mode == "rss":
            if cls._is_image_domain_dataset(dataset_type):
                return (
                    1,
                    f"coil_processing_mode='rss' on image-domain "
                    f"dataset_type='{dataset_type}' collapses to "
                    f"1-channel magnitude (mirrors "
                    f"_apply_coil_processing's is_kspace=False branch)",
                )
            return 2, "coil_processing_mode='rss' produces 2 channels (real+imag RSS)"

        if coil_mode == "magnitude":
            return 1, "coil_processing_mode='magnitude' produces 1 channel (magnitude)"

        if coil_mode == "rss_image" and stacked_combine == "per_contrast":
            return (
                2,
                "rss_image with pairing.stacked_combine='per_contrast': one channel per contrast",
            )
        if coil_mode == "rss_image":
            return (
                1,
                "coil_processing_mode='rss_image' produces 1 channel (RSS magnitude image; k-space inputs IFFT-ed first)",
            )

        if coil_mode == "svd":
            if dataset_type == "m4raw":
                return (
                    None,
                    "coil_processing_mode='svd' is refused on dataset_type='m4raw' "
                    "(no SVD compression there) — no channel count to derive",
                )
            if num_virtual_coils is None:
                return (
                    None,
                    "coil_processing_mode='svd' but num_virtual_coils is unset — "
                    "skipping strict channel check",
                )
            expected = 2 * num_virtual_coils
            return (
                expected,
                f"coil_processing_mode='svd' with num_virtual_coils={num_virtual_coils} "
                f"produces {expected} channels (2 × {num_virtual_coils})",  # noqa: RUF001
            )

        if coil_mode == "flatten":
            return (
                None,
                f"coil_processing_mode='flatten' with in_channels={in_channels} "
                f"(implies {in_channels // 2} physical coils) — exact count "
                f"depends on file",
            )

        if coil_mode == "none":
            return (
                None,
                f"coil_processing_mode='none' — data channels depend on file. "
                f"Model expects in_channels={in_channels}",
            )

        return (
            None,
            f"coil_processing_mode='{coil_mode}' is unrecognized — skipping check",
        )

    # ─────────────────────────────────────────────────────────────── #
    # F7-Hoist / 2026-05-17 round 6 — adapter-aware channel resolution
    #
    # F7 (round 4) added a transparency warning whenever
    # ``adapters.pre_model`` was declared, because the static
    # ``check_domain_alignment`` couldn't model the adapter's effect.
    # F7-Hoist promotes the warning to a hard error for the FOUR
    # known adapters whose channel transform is deterministic:
    #
    #   adapter                                effect (real-valued in)
    #   -----------------------------------    ----------------------
    #   rss_coils_to_magnitude                 (..., C, ...) → (..., 1, ...)
    #   magnitude_from_complex                 (..., 2C, ...) → (..., C, ...)
    #   real_imag_interleave_to_complex        (..., 2C, ...) → (..., C, ...) complex
    #   complex_to_real_imag_interleave        (..., C, ...) complex → (..., 2C, ...) real
    #
    # See ``src/data/adapters/channels.py`` for the implementations.
    # When all chain steps are known, the audit folds the expected
    # output channel count and compares it to ``model.in_channels``.
    # Unknown adapter names fall back to the round-4 warning.
    #
    # Audit anchor: TODO/audit/smoke_audit_20260516.md §F7-Hoist.
    # ─────────────────────────────────────────────────────────────── #

    # adapter_name → callable((channels, is_complex)) → (channels, is_complex).
    # The FFT pair coerces its input through ``fft_ops._to_complex``: a real
    # tensor with an even channel count is de-interleaved to C/2 complex
    # channels, any other real tensor becomes C complex channels.
    _ADAPTER_CHANNEL_EFFECTS = {  # noqa: RUF012
        "rss_coils_to_magnitude": (lambda c, z: (1, False)),
        "magnitude_from_complex": (lambda c, z: (c, False) if z or c % 2 else (c // 2, False)),
        "real_imag_interleave_to_complex": (
            lambda c, z: (c, True) if z else (max(c // 2, 1) if c % 2 == 0 else c, True)
        ),
        "complex_to_real_imag_interleave": (lambda c, z: (c * 2, False)),
        "kspace_to_real_imag_interleave": (lambda c, z: (c * 2, False)),
        "fft_image_to_kspace": (lambda c, z: (c if z or c % 2 else c // 2, True)),
        "ifft_kspace_to_image": (lambda c, z: (c if z or c % 2 else c // 2, True)),
        # The 3-D ↔ 2-D rank adapters and the unflatten pair keep both the
        # channel count and the dtype.
        "slice_3d_to_2d": (lambda c, z: (c, z)),
        "gather_2d_to_3d": (lambda c, z: (c, z)),
        "flatten_spatial_to_1d": (lambda c, z: (c, z)),
        "unflatten_1d_to_spatial": (lambda c, z: (c, z)),
    }

    def _fold_pre_model_channels(
        self, names: list[str], channels: int
    ) -> tuple[int, list[str]] | None:
        """Fold ``channels`` through the named adapters; ``None`` if any name is unknown.

        The one owner of the adapter channel walk, for ``pre_model`` and
        ``pre_loss_target`` alike. A complex final tensor is converted to
        real-interleaved (2C) by the strategy's complex guard, so that doubling is
        applied here, once, at the end of the chain.
        """
        if any(n not in self._ADAPTER_CHANNEL_EFFECTS for n in names):
            return None
        c, z = channels, False
        trail: list[str] = []
        for n in names:
            c_before = f"{c}{'c' if z else ''}"
            c, z = self._ADAPTER_CHANNEL_EFFECTS[n](c, z)
            trail.append(f"{n}: {c_before} → {c}{'c' if z else ''}")
        if z:
            trail.append(f"complex guard: {c}c → {2 * c}")
            c = 2 * c
        return c, trail
