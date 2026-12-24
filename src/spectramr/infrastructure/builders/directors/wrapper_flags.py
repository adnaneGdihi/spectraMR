"""The ``data.expose_*`` flags and which optional dataset wrappers a data config declares."""

#: fMRI/SFC ``data.expose_*`` keys that activate SFCConformalFMRIKeysWrapper.
_SFC_EXPOSE_KEYS = (
    "expose_conformal_jacobian",
    "expose_cortex_flatten_grid",
    "expose_glm_design_matrix",
    "expose_scanner_id",
    "expose_site_id",
    "expose_field_strength",
)


def resolve_sfc_expose_flags(data_config) -> dict[str, bool]:
    """Resolve the ``expose_*`` keys that gate ``SFCConformalFMRIKeysWrapper``.

    The mrixfields cross-field dataset emits per-sample ``field_strength`` itself
    (unconditionally, in ``__getitem__``), so its ``expose_field_strength`` must NOT
    activate the fMRI/SFC keys wrapper — otherwise every cross-field/flow/bridge
    dataset gets a spurious (no-op) fMRI wrapper stacked around it (#9). Extracted
    as a pure helper so this exclusion is unit-testable.

    Reads ``data.expose.<leaf>``, not the flat ``data.expose_<leaf>`` these keys
    are named for. Phase 9a folded them into an ``expose:`` sub-block; because
    the read is by STRING, the stale spelling returned ``False`` instead of
    raising, so every flag was permanently off and the wrapper was never
    constructed — an inert mechanism, not a crash (pitfall #16). The flat
    spelling is still accepted so an unmigrated caller keeps working, and the
    returned dict keeps the legacy key names because they are the wrapper's
    kwarg contract.
    """
    expose = getattr(data_config, "expose", None)

    def _declared(legacy_key: str) -> bool:
        canonical = getattr(expose, legacy_key.removeprefix("expose_"), None)
        if canonical is not None:
            return bool(canonical)
        return bool(getattr(data_config, legacy_key, False))

    flags = {k: _declared(k) for k in _SFC_EXPOSE_KEYS}
    if getattr(data_config, "dataset_type", None) == "mrixfields":
        flags["expose_field_strength"] = False
    return flags


def optional_wrappers_declared(data_config) -> tuple[str, ...]:
    """The dataset wrappers ``data_config`` declares."""
    meta = getattr(data_config, "meta_learning", None)
    lazy = getattr(data_config, "latent_diffusion", None)
    return tuple(
        name
        for name, on in (
            ("meta_learning", meta is not None and meta.enabled),
            ("lazy_encode", lazy is not None and lazy.enabled),
            ("sfc_keys", any(resolve_sfc_expose_flags(data_config).values())),
        )
        if on
    )
