"""Per-domain location overrides of ``data.multi_domain`` for the data pipeline director."""


# Where each ``data.multi_domain.domains[].<field>`` override lands in the data
# config. The entry keeps the short spellings (it names a DOMAIN's location, not
# a `data:` path); the destinations are the canonical post-decomposition paths
# from RENAMES -- `data.data_root` -> `data.source.root`, `data.index_path` ->
# `data.source.index_path`. `dataset_type` stays at the top level: RENAMES marks
# it deliberately un-folded because it is a dispatch key, not a location.
_DOMAIN_OVERRIDE_DESTINATIONS: dict[str, tuple[str, ...]] = {
    "data_root": ("source", "root"),
    "index_path": ("source", "index_path"),
    "validation_index_path": ("source", "validation_index_path"),
    "dataset_type": ("dataset_type",),
}


def _apply_domain_overrides(config, domain):
    """Return a copy of ``config`` with one domain's location overrides applied.

    Every hop is gated on ``model_fields`` so a destination that MOVES raises
    here instead of writing an attribute nothing reads. That is not defensive
    padding: the previous implementation used ``object.__setattr__`` to set
    ``data_root``/``index_path`` directly on the data config, and those names
    moved into ``data.source`` on 2026-07-31. The write still "succeeded" --
    it created a shadow attribute that read back correctly while the dataset
    builder went on reading ``data.source.root`` -- so every domain silently
    loaded the SAME corpus under a different tag (pitfall #16).

    Args:
        config: The frozen parent settings (or a bare data config).
        domain: One ``DomainConfigSchema`` entry.

    Returns:
        A new settings object; the parent is never mutated.

    Raises:
        AttributeError: If an override's destination path no longer exists.
    """
    has_parent = hasattr(config, "data")
    data_cfg = config.data if has_parent else config

    for field, path in _DOMAIN_OVERRIDE_DESTINATIONS.items():
        value = getattr(domain, field, None)
        if value is None:
            continue

        # Walk to the owner of the leaf, checking each hop declares the next.
        owner = data_cfg
        for hop in path[:-1]:
            if hop not in type(owner).model_fields:
                raise AttributeError(
                    f"multi_domain domain '{domain.name}' overrides '{field}', "
                    f"whose destination '{'.'.join(path)}' is stale: "
                    f"{type(owner).__name__} declares no '{hop}' block. "
                    "Update _DOMAIN_OVERRIDE_DESTINATIONS to the current "
                    "canonical path (see config/schemas/renames.py)."
                )
            owner = getattr(owner, hop)

        leaf = path[-1]
        if leaf not in type(owner).model_fields:
            raise AttributeError(
                f"multi_domain domain '{domain.name}' overrides '{field}', "
                f"whose destination '{'.'.join(path)}' is stale: "
                f"{type(owner).__name__} declares no '{leaf}' field. "
                "Update _DOMAIN_OVERRIDE_DESTINATIONS to the current "
                "canonical path (see config/schemas/renames.py)."
            )

        # Rebuild bottom-up. `model_copy` on a frozen model returns a new
        # instance; the membership gate above is what makes a moved name loud.
        patched = owner.model_copy(update={leaf: value})
        for depth in range(len(path) - 2, -1, -1):
            parent = data_cfg
            for hop in path[:depth]:
                parent = getattr(parent, hop)
            patched = parent.model_copy(update={path[depth]: patched})
        data_cfg = patched

    if not has_parent:
        return data_cfg
    return config.model_copy(update={"data": data_cfg})
