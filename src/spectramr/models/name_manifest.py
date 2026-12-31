"""The names ``MODEL_REGISTRY`` holds after a full population, readable without importing a model.

Config loading validates ``model.model_type`` against this list, so it no longer pays for
``populate_model_registry()`` (about 7 s of imports). The list is generated from the live
registry, never edited by hand: ``@register_model`` decorators and the alias passes stay the
only owners of which names exist, and ``tests/unit/models/test_name_manifest.py`` fails when
the file disagrees with a full population.

Regenerate with ``python -m spectramr.models.name_manifest --write``.
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
from collections.abc import Iterable
from pathlib import Path

MANIFEST_PATH = Path(__file__).with_name("model_names.json")
REGENERATE_COMMAND = "python -m spectramr.models.name_manifest --write"
logger = logging.getLogger(__name__)


@functools.cache
def manifest_names() -> frozenset[str]:
    """Every in-tree ``model_type`` name (decorated names and aliases)."""
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return frozenset(data["names"])


def manifest_problems(manifest: Iterable[str], registered: Iterable[str]) -> list[str]:
    """Each disagreement between the manifest and a fully populated registry, one line each."""
    listed, live = set(manifest), set(registered)
    problems = [
        f"registered but missing from {MANIFEST_PATH.name}: {name!r}"
        for name in sorted(live - listed)
    ]
    problems += [
        f"listed in {MANIFEST_PATH.name} but not registered by any module: {name!r}"
        for name in sorted(listed - live)
    ]
    return problems


def registered_in_tree_names() -> list[str]:
    """Populate the registry and return its names; refuse when the result would not be in-tree only."""
    from spectramr.models.init_registry import get_registry_import_failures, populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY
    from spectramr.plugins import plugin_sources_present

    if plugin_sources_present():
        raise RuntimeError(
            "a plugin source is active (SPECTRAMR_PLUGINS or a spectramr entry point); "
            "its names would leak into the in-tree manifest. Unset it and rerun."
        )
    populate_model_registry()
    failures = get_registry_import_failures()
    if failures:
        lines = "\n".join(f"  - {mod}: {err}" for mod, err in sorted(failures.items()))
        raise RuntimeError(
            f"the model catalog is INCOMPLETE ({len(failures)} module(s) failed to import), so "
            f"the manifest cannot be generated or checked in this environment:\n{lines}"
        )
    # A plugin imported earlier in the process (tests do this) is not an in-tree name.
    return sorted(
        name
        for name, entry in MODEL_REGISTRY.items()
        if getattr(entry.get("class"), "__module__", "").startswith("spectramr.")
    )


def write_manifest(names: Iterable[str], path: Path = MANIFEST_PATH) -> None:
    payload = {"generated_by": REGENERATE_COMMAND, "names": sorted(set(names))}
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="regenerate the manifest")
    mode.add_argument("--check", action="store_true", help="exit 1 when the manifest is stale")
    args = parser.parse_args(argv)
    names = registered_in_tree_names()
    if args.write:
        write_manifest(names)
        logger.info("wrote %d names to %s", len(names), MANIFEST_PATH)
        return 0
    problems = manifest_problems(manifest_names(), names)
    for line in problems:
        logger.error(line)
    if problems:
        logger.error("regenerate with: %s", REGENERATE_COMMAND)
    return 1 if problems else 0


if __name__ == "__main__":
    logger.addHandler(logging.StreamHandler())
    logger.setLevel(logging.INFO)
    raise SystemExit(main())
