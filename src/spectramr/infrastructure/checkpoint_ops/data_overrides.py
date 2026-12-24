"""The ``data:`` block of an operation YAML: the manifest paths it may point a loader at (X3).

Only ``data.source.<key>`` for a key some declared loader reads is accepted; anything else
raises, so a knob is never advertised without a reader (rule 8).
"""

from collections.abc import Collection, Mapping
from typing import Any

#: ``LoaderSpec.manifest_key`` values an operation YAML may override.
OVERRIDABLE_KEYS: tuple[str, ...] = ("calibration_index_path", "test_index_path")


def source_overrides(
    data: Mapping[str, Any], *, read_by_loaders: Collection[str]
) -> dict[str, str]:
    """The validated ``data.source`` overrides; an unknown, unread or non-path entry raises.

    Pure: runs before any file is read. ``read_by_loaders`` is the set of manifest keys the
    operation's declared loaders read.
    """
    if not data:
        return {}
    if set(data) != {"source"} or not isinstance(data["source"], Mapping):
        raise ValueError(
            f"`data:` of an operation may only hold `source:` with {list(OVERRIDABLE_KEYS)}; "
            f"got {sorted(data)}"
        )
    source = dict(data["source"])
    for key, value in source.items():
        if key not in OVERRIDABLE_KEYS:
            raise ValueError(
                f"data.source.{key} cannot be overridden; allowed: {list(OVERRIDABLE_KEYS)}"
            )
        if key not in read_by_loaders:
            raise ValueError(
                f"data.source.{key} is read by none of the operation's declared loaders"
            )
        if not isinstance(value, str) or not value:
            raise ValueError(f"data.source.{key} must be a non-empty path string; got {value!r}")
    return source


def apply_source_overrides(settings: Any, overrides: Mapping[str, str]) -> Any:
    """``settings`` with ``data.source`` carrying ``overrides``; the frozen original is untouched."""
    if not overrides:
        return settings
    source = settings.data.source.model_copy(update=dict(overrides))
    return settings.model_copy(update={"data": settings.data.model_copy(update={"source": source})})
