"""Build-time and forward-time guards of the k-space cold-diffusion generator."""

import logging

import torch

logger = logging.getLogger(__name__)


def _gate_complex_unet_knobs(self, kwargs: dict, backbone_type: str) -> None:
    """Route the complex_unet-only knobs to the backbone that consumes them.

    The legality of each knob is :func:`backbone_kwargs_defects`'s, checked
    before this runs. Both families are popped and re-injected rather than left
    in place: a key left in ``kwargs`` reaches ``build_backbone`` and every other
    backbone's ``**kwargs``, where it is swallowed without a word. Each key is
    popped with a literal string, never a loop.
    """
    feature_norm = kwargs.pop("kspace_feature_norm", "none")
    bands = kwargs.pop("radial_band_tokens_bands", 0)
    token_dim = kwargs.pop("radial_band_tokens_dim", None)
    token_max_log = kwargs.pop("radial_band_tokens_max_log", None)
    if backbone_type != "complex_unet":
        return

    kwargs["kspace_feature_norm"] = feature_norm
    if not bands:
        return
    kwargs["radial_band_tokens_bands"] = int(bands)
    kwargs["radial_band_tokens_rungs"] = int(self.num_timesteps)
    if token_dim is not None:
        kwargs["radial_band_tokens_dim"] = int(token_dim)
    if token_max_log is not None:
        kwargs["radial_band_tokens_max_log"] = float(token_max_log)


def _bind_attention_blocks_to_self(self) -> None:
    """Set ``_parent_generator`` on every KAN attention block.

    Called once at the end of __init__. The block uses this back-ref
    to pull S-maps from the generator's stash without needing to be
    threaded the maps through intermediate forward signatures.

    We must use a ``weakref`` here: a direct ``self`` assignment is
    auto-registered as a child by ``nn.Module.__setattr__`` (which
    treats any nn.Module attribute as a submodule). That creates a
    parent ↔ child cycle and ``self.to(device)`` / ``self.modules()``
    recurse forever (RecursionError: maximum recursion depth
    exceeded). The block already supports a callable ref — see
    ``_pull_smaps_from_context`` — so a weakref drops in cleanly.
    """
    import weakref

    from spectramr.models.blocks.dual_domain_attention_kan import (
        KANGatedDualDomainAttention,
    )

    gen_ref = weakref.ref(self)
    for module in self.modules():
        if isinstance(module, KANGatedDualDomainAttention):
            # Use object.__setattr__ to bypass nn.Module's __setattr__,
            # which would otherwise try to register the weakref as
            # a buffer/parameter. weakref.ref is not a Module so the
            # registration would silently slot it into _non_persistent_*,
            # but skipping the override removes any ambiguity.
            object.__setattr__(module, "_parent_generator", gen_ref)


def _assert_measurement_reaches_declared_mechanisms(
    self, kwargs: dict, x_out: torch.Tensor, generator_dc: bool = True
) -> None:
    """Fail loudly when a declared physics mechanism has nothing to act on.

    Data consistency and the output magnitude bound are BOTH gated on
    ``kwargs["kspace_measured"]``, and both used to skip in silence when it
    was absent or batch-mismatched. That makes ``dc_method: hard``,
    ``physics.data_consistency.enabled`` and ``output_kspace_clip_ratio``
    into facade knobs (pitfall #16): the YAML advertises them, the audit
    accepts them, provenance stamps them, and the forward quietly returns the
    raw backbone proposal instead.

    The signature is unmistakable once you look for it, and it is exactly
    what this guard prevents shipping unannounced. Measured on this
    generator at ``in/out_channels=8`` with compressed k-space peaking at
    4.7, an untrained net returns ``|k|max`` **6.11** with the measurement
    present -- pinned to the band-local ceiling, identical at t=6 and t=27 --
    against **18.95** without it. The experiment_11 ``attention_none``
    snapshot recorded 134.0 at step 6, 22x a bound the measurement-present
    path cannot exceed at any timestep.

    What that unbounded output does downstream is NOT settled, and the
    distinction matters enough to state: an out-of-range but finite
    prediction still renders. Measured against
    ``MetricsTracker._normalize_images`` -- percentile windowing, not
    min-max -- a prediction whose bulk sits at std 1.6 with up to 10% of
    bins past ``DECOMPRESS_MAGNITUDE_CEILING`` saves as an ordinary
    full-range PNG (``png_max=255``). That saver emits a bit-exact black
    image in three cases only: an all-zero prediction, a constant one, or
    one containing NaN. The experiment_11 validation PNGs are bit-exact
    black (``min=max=0``, all 8 samples) beside clean ground truth, so the
    prediction reaching the saver was one of those three -- which an
    unbounded head can reach via the ``expm1`` -> ``* scale`` overflow the
    ceiling above exists to prevent, but which this guard does not by
    itself prove. Establishing which requires the prediction tensor, i.e.
    the pre/post-DC snapshot that the tag split restores.

    The output bound is training-only by design: the reverse sampler enforces its
    own bound via ``reverse_clip_ratio`` and legitimately runs without this kwarg.
    The evaluation-time checks are for :attr:`consumes_measurement` backbones,
    whose own DC needs the measurement at every call, and for the generator's
    own DC layer while ``generator_dc`` is on: a caller that does not own the
    measurement (the reverse sampler, a shape probe) passes ``generator_dc=False``.

    A batch MISMATCH warns rather than raises, and the difference is not
    squeamishness. Absence is unambiguously a wiring bug -- the training
    strategy supplies the kwarg in ``_build_generator_kwargs``, so nothing
    legitimate reaches the forward without it. A mismatch, by contrast, has
    one known-legitimate cause that predates this guard: for a genuine 5-D
    (D>1) batch the prediction is restored to ``[B, C, H, W, D]`` while the
    measurement stays flattened to ``[B*D, C, H, W]``, and skipping the
    per-sample ceiling there was a priced decision, not an oversight.
    Raising would break every D>1 arm to fix a D=1 cohort's problem. The
    warning removes the silence, which is the part that actually cost time.

    The Tier-2 audit probe used to trip this raise on every arm that
    declares either mechanism, because
    :func:`~spectramr.infrastructure.validation.forward_probe.synthetic_forward_probe`
    builds its forward call from the signature and both kwargs arrive via
    ``**kwargs``. That is fixed at the caller, not here — see
    :meth:`synthetic_forward_probe_kwargs`, which declares the contract so
    the probe exercises DC and the output bound for real. Suppressing the
    guard under ``torch.no_grad`` or for probes would have been the wrong
    repair: it would make the probe grade an identity path.

    Raises:
        ValueError: When training with DC or the output clip declared and
            ``kspace_measured`` is missing entirely; or when DC specifically
            is declared and ``mask`` is missing, since the projection is
            gated on both and would otherwise skip in silence; or, in
            evaluation, when the DC layer is built, ``generator_dc`` is on and
            either input is missing.
    """
    if not self.training:
        # A backbone with its own DC was trained with the measurement between its
        # blocks; sampling it without one is a different network (audit F2).
        if self.consumes_measurement and kwargs.get("kspace_measured") is None:
            raise ValueError(
                f"[KSpaceColdDiffusionGenerator] backbone_type={self.backbone_type!r} "
                "runs its own data consistency on `kspace_measured`, and this "
                "evaluation forward received none, so that DC would be skipped "
                "while training always applied it. Pass `kspace_measured` (the "
                "reverse sampler's `denoise` does this for such backbones)."
            )
        if self.dc_layer is not None and generator_dc:
            missing = [k for k in ("mask", "kspace_measured") if kwargs.get(k) is None]
            if missing:
                raise ValueError(
                    f"[KSpaceColdDiffusionGenerator] this arm builds a data-consistency layer "
                    f"(dc_method={self.dc_method!r}) and this evaluation forward has "
                    f"generator_dc on but received no {' and no '.join(f'`{k}`' for k in missing)}, "
                    "so the layer would be skipped in silence. Pass both, or pass "
                    "`generator_dc=False` when the caller owns data consistency or only "
                    "wants the backbone proposal (the reverse sampler and shape probes do)."
                )
        return

    declared = []
    if self.dc_layer is not None:
        declared.append(f"data consistency (dc_method={self.dc_method!r})")
    if self._output_kspace_clip_ratio is not None:
        declared.append(
            f"output magnitude bound (output_kspace_clip_ratio={self._output_kspace_clip_ratio})"
        )
    if not declared:
        return

    measured = kwargs.get("kspace_measured")
    if measured is None:
        raise ValueError(
            f"[KSpaceColdDiffusionGenerator] this arm declares "
            f"{' and '.join(declared)}, but the training forward received no "
            f"`kspace_measured`. Both mechanisms are gated on it, so the "
            f"model would return the unconstrained backbone proposal while "
            f"the config, the audit and provenance all report them as "
            f"active. Pass the measured k-space (the training strategy does "
            f"this in `_build_generator_kwargs`), or drop the knobs from "
            f"`model_kwargs`/`physics.data_consistency` so the arm stops "
            f"advertising physics it does not apply."
        )
    # The DC branch is gated on `mask is not None` as WELL as the
    # measurement (see the `if mask is not None and measured_kspace is not
    # None` at the top of the data-consistency block), so a forward carrying
    # `kspace_measured` and no `mask` passed this guard and still skipped
    # data consistency in silence -- the same facade, one level behind the
    # check that was written to close it. Scoped to the mechanisms that
    # actually read the mask: the output magnitude bound needs only the
    # measurement, so an arm declaring the clip alone is untouched.
    if self.dc_layer is not None and kwargs.get("mask") is None:
        raise ValueError(
            f"[KSpaceColdDiffusionGenerator] this arm declares data "
            f"consistency (dc_method={self.dc_method!r}) and the training "
            f"forward received `kspace_measured` but no `mask`. The "
            f"data-consistency projection is gated on BOTH, so it would be "
            f"skipped silently while the config, the audit and provenance "
            f"report it as active -- there is no notion of a 'sampled bin' "
            f"to be consistent with without the sampling mask. Pass the "
            f"mask (the training strategy does this in "
            f"`_build_generator_kwargs`), or drop `dc_method` so the arm "
            f"stops advertising a projection it does not apply."
        )
    if measured.shape[0] != x_out.shape[0] and not self._warned_measurement_batch:
        self._warned_measurement_batch = True
        logger.warning(
            "[KSpaceColdDiffusionGenerator] `kspace_measured` batch %d does "
            "not match the prediction batch %d (shapes %s vs %s), so the "
            "per-sample ceiling for %s cannot broadcast and %s NOT applied "
            "on this forward. Expected for a genuine 5-D (D>1) batch, where "
            "the prediction is restored to [B, C, H, W, D] while the "
            "measurement stays flattened to [B*D, C, H, W]. If this arm is "
            "D=1, it is a wiring bug: flatten both the same way before the "
            "forward. Logged once per model instance.",
            measured.shape[0],
            x_out.shape[0],
            tuple(measured.shape),
            tuple(x_out.shape),
            " and ".join(declared),
            "they are" if len(declared) > 1 else "it is",
        )
