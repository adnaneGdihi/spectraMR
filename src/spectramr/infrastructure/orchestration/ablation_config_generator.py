"""Ablation Config Generator — Parameter sweep config generation.

Generates experiment YAML configs from a base config + sweep axes.
Supports grid search and random sampling.
"""

from __future__ import annotations

import copy
import itertools
import logging
import re
from pathlib import Path
from typing import Any, Literal

from spectramr.config.io import read_yaml_dict, write_yaml_dict
from spectramr.config.schemas.campaign import AblationAxisSchema
from spectramr.config.schemas.renames import canonical_override_path
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.hpo.dotted_override import canonicalise_path_in

logger = logging.getLogger(__name__)

__all__ = ["AblationConfigGenerator"]


class AblationConfigGenerator:
    """Generate YAML configs from a base config + parameter sweep axes.

    For grid mode with 2 axes of sizes [4, 3] → 12 configs.
    For random mode, samples N configs from the joint space.
    """

    @staticmethod
    def generate(
        base_config_path: str,
        axes: list[AblationAxisSchema],
        output_dir: str,
        mode: Literal["grid", "random"] = "grid",
        n_random_samples: int = 10,
        seed: int = 42,
    ) -> list[str]:
        """Generate ablation config files.

        Args:
            base_config_path: Path to the base experiment YAML.
            axes: List of AblationAxisSchema defining the sweep.
            output_dir: Directory to write generated configs.
            mode: 'grid' for full factorial, 'random' for random sampling.
            n_random_samples: Number of samples for random mode.
            seed: Master of the ``ablation_axes`` stream for random mode (the design is fixed by it).

        Returns:
            List of paths to generated config files.

        Raises:
            FileNotFoundError: If base config does not exist.
            ValueError: If any axis config_path is invalid.
        """
        base_path = Path(base_config_path)
        if not base_path.exists():
            raise FileNotFoundError(f"Base config not found: {base_config_path}")

        # Route the raw load through the config-layer helper so the
        # SSOT pre-commit guard (tests/unit/test_no_yaml_reparse.py)
        # stays clean — see TODO/backlog_ssot_and_layering_cleanup.md.
        base_config = read_yaml_dict(base_path)

        # Validate all axis paths exist in base config
        for axis in axes:
            _get_nested(base_config, canonicalise_path_in(base_config, axis.config_path))

        # Generate parameter combinations
        if mode == "grid":
            combinations = list(itertools.product(*[a.values for a in axes]))
        elif mode == "random":
            rng = SeedPlan(master=seed).numpy_generator("ablation_axes")
            all_combos = list(itertools.product(*[a.values for a in axes]))
            n = min(n_random_samples, len(all_combos))
            indices = rng.choice(len(all_combos), size=n, replace=False)
            combinations = [all_combos[i] for i in sorted(indices)]
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'grid' or 'random'.")

        # Create output directory
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        generated_paths: list[str] = []
        base_name = base_path.stem

        for combo_idx, combo in enumerate(combinations):
            # Deep copy the base config
            config = copy.deepcopy(base_config)

            # Apply each axis value
            suffix_parts = []
            for axis, value in zip(axes, combo, strict=True):
                _set_nested(config, canonical_override_path(axis.config_path), value)
                # Build a readable suffix
                label = axis.label or axis.config_path.rsplit(".", maxsplit=1)[-1]
                suffix_parts.append(f"{label}={value}")

            # Update metadata name
            ablation_suffix = "_".join(s.replace(".", "_").replace("=", "_") for s in suffix_parts)
            ablation_name = f"{base_name}_ablation_{ablation_suffix}"

            if "metadata" in config:
                config["metadata"]["name"] = ablation_name
                config["metadata"]["description"] = f"Ablation: {', '.join(suffix_parts)}"
                # Tags can be a list of strings or a dict — handle both
                tags = config["metadata"].get("tags")
                if isinstance(tags, list):
                    if "ablation" not in tags:
                        tags.append("ablation")
                elif isinstance(tags, dict):
                    tags["ablation"] = "true"
                    tags["ablation_index"] = str(combo_idx)
                else:
                    config["metadata"]["tags"] = {
                        "ablation": "true",
                        "ablation_index": str(combo_idx),
                    }

            # Update output directory if present
            if "training" in config and "output_dir" in config["training"]:
                config["training"]["output_dir"] = str(out_dir / "results" / ablation_name)

            # Write config (via the config-layer helper for SSOT hygiene).
            config_path = out_dir / f"{ablation_name}.yaml"
            write_yaml_dict(config, config_path)

            generated_paths.append(str(config_path))
            logger.debug(f"Generated ablation config: {config_path}")

        logger.info(
            f"Generated {len(generated_paths)} ablation configs "
            f"({mode} mode, {len(axes)} axes) in {out_dir}"
        )

        return generated_paths

    @staticmethod
    def summarise_sweep(
        axes: list[AblationAxisSchema],
    ) -> str:
        """Return a human-readable summary of the sweep space.

        Args:
            axes: List of ablation axes.

        Returns:
            Formatted string describing the sweep.
        """
        lines = ["Ablation Sweep Summary", "=" * 40]
        total = 1
        for axis in axes:
            label = axis.label or axis.config_path
            n = len(axis.values)
            total *= n
            lines.append(f"  {label}: {axis.values} ({n} levels)")
        lines.append(f"  Total combinations (grid): {total}")
        return "\n".join(lines)


# ── Internal helpers ─────────────────────────────────────────────────


_SUBSCRIPT = re.compile(r"\[([^\[\]]*)\]")


def _parse_path(dotted_path: str) -> list[tuple[str, Any]]:
    """Split a path into ``("key", name)``, ``("index", i)`` and ``("name", value)`` steps.

    ``image_losses[1]`` is a key then an index; ``image_losses[name=l1]`` is a key
    then a name match. Malformed segments raise rather than being read leniently.
    """
    steps: list[tuple[str, Any]] = []
    for segment in dotted_path.split("."):
        key, bracket, rest = segment.partition("[")
        if not key or "]" in key:
            raise ValueError(f"Config path '{dotted_path}': malformed segment '{segment}'")
        steps.append(("key", key))
        if not bracket:
            continue
        subscripts = _SUBSCRIPT.findall(bracket + rest)
        if "".join(f"[{t}]" for t in subscripts) != bracket + rest:
            raise ValueError(f"Config path '{dotted_path}': malformed subscript in '{segment}'")
        for token in subscripts:
            if re.fullmatch(r"\d+", token):
                steps.append(("index", int(token)))
            elif token.startswith("name=") and len(token) > len("name="):
                steps.append(("name", token[len("name=") :]))
            else:
                raise ValueError(
                    f"Config path '{dotted_path}': subscript '[{token}]' must be a "
                    "non-negative index or name=<entry name>"
                )
    return steps


def _slot(current: Any, step: tuple[str, Any], dotted_path: str) -> tuple[Any, Any]:
    """Return ``(container, key)`` so that ``container[key]`` is the step's target."""
    kind, arg = step
    if kind == "key":
        if not isinstance(current, dict) or arg not in current:
            raise KeyError(f"Config path '{dotted_path}' not found: key '{arg}' missing")
        return current, arg
    if not isinstance(current, list):
        raise TypeError(
            f"Config path '{dotted_path}': a list subscript applies to a list, "
            f"got {type(current).__name__}"
        )
    if kind == "index":
        if not 0 <= arg < len(current):
            raise IndexError(
                f"Config path '{dotted_path}': index {arg} out of range for a list of "
                f"length {len(current)}"
            )
        return current, arg
    matches = [
        i for i, entry in enumerate(current) if isinstance(entry, dict) and entry.get("name") == arg
    ]
    if len(matches) != 1:
        raise KeyError(
            f"Config path '{dotted_path}': name '{arg}' matches {len(matches)} entries, "
            "expected exactly one"
        )
    return current, matches[0]


def _get_nested(config: dict, dotted_path: str) -> Any:
    """Traverse a nested config by dotted path, with ``[i]`` and ``[name=x]`` list segments.

    Raises:
        KeyError: A key is missing, or a name matches zero or several entries.
        IndexError: A list index is out of range.
        TypeError: A list subscript is applied to a non-list.
        ValueError: The path is malformed.
    """
    current: Any = config
    for step in _parse_path(dotted_path):
        container, key = _slot(current, step, dotted_path)
        current = container[key]
    return current


def _set_nested(config: dict, dotted_path: str, value: Any) -> None:
    """Set the value at a dotted path (same segment grammar as :func:`_get_nested`).

    The final segment must be a key or an index; a name match addresses an
    entry, not a value, so it cannot be the target.
    """
    steps = _parse_path(dotted_path)
    if steps[-1][0] == "name":
        raise ValueError(f"Config path '{dotted_path}': a name match cannot be the sweep target")
    current: Any = config
    for step in steps[:-1]:
        container, key = _slot(current, step, dotted_path)
        current = container[key]
    container, key = _slot(current, steps[-1], dotted_path)
    container[key] = value
