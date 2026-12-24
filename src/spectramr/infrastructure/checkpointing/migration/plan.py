"""What a pre-1.0 run directory holds, classified before anything is read or written."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from spectramr.infrastructure.checkpointing.layout import native_tag
from spectramr.infrastructure.checkpointing.migration.envelopes import SIDECAR
from spectramr.infrastructure.checkpointing.migration.to_v2 import read_raw
from spectramr.infrastructure.checkpointing.select import pre_v1_names

#: The director's periodic and step-less names, and the service's step and last names.
_STEP_SOURCE = re.compile(
    r"checkpoint_(?:epoch_\d+_step_\d+\.pt|epoch_\d+\.pt|step_\d+\.(?:pt|pth|safetensors)"
    r"|last\.(?:pt|pth|safetensors))"
)
_NAMED_STEP = re.compile(
    r"checkpoint_(?:epoch_\d+_step_(?P<a>\d+)\.pt|step_(?P<b>\d+)\.(?:pt|pth|safetensors))"
)
_BEST_SOURCE = re.compile(r"checkpoint_best\.(?:pt|pth|safetensors)")
_OLD_TAG = re.compile(r"epoch_\d{4,}_step_(?P<step>\d{6,})")
_V1_TAG = re.compile(r"step_\d{8,}|best")
DEEPSPEED_DIR = "deepspeed"
STAGING_INFIX = ".converting"
#: Staged files live here, with the codec's own ``tmp*.tmp`` temps; the converter owns
#: the whole directory, so clearing it after a crash never touches a user's file.
STAGING_DIR = ".convert_v1_staging"


@dataclass
class Plan:
    """Every entry the converter will touch; nothing outside it is read or removed."""

    sources: list[tuple[Path, str]] = field(default_factory=list)
    aliases: list[Path] = field(default_factory=list)
    leftovers: list[Path] = field(default_factory=list)
    stale_staging: Path | None = None
    engine_roots: list[Path] = field(default_factory=list)
    tag_renames: list[tuple[Path, Path]] = field(default_factory=list)
    latest_rewrites: list[tuple[Path, str]] = field(default_factory=list)
    unknown_tags: list[Path] = field(default_factory=list)

    @property
    def engine_keys(self) -> frozenset[str]:
        return frozenset(root.name for root in self.engine_roots)

    def has_tag(self, tag: str) -> bool:
        """Whether every engine root holds ``tag`` once the renames have run."""
        renamed = {new for _old, new in self.tag_renames}
        return bool(self.engine_roots) and all(
            (root / tag).is_dir() or root / tag in renamed for root in self.engine_roots
        )

    def touched_names(self) -> set[str]:
        return {p.name for p, _ in self.sources} | {p.name for p in self.aliases + self.leftovers}


def name_step(path: Path) -> int | None:
    """The step a source's name carries; both writers named it from the payload's step."""
    match = _NAMED_STEP.fullmatch(path.name)
    return int(match["a"] or match["b"]) if match else None


def _same_bytes(a: Path, b: Path) -> bool:
    if a.stat().st_size != b.stat().st_size:
        return False
    with a.open("rb") as fa, b.open("rb") as fb:
        while chunk := fa.read(1 << 24):
            if chunk != fb.read(1 << 24):
                return False
    return True


def is_alias_of(path: Path, legacy: Path) -> bool:
    """Whether ``path`` is the alias the old writers published for ``legacy``.

    A symlink must point at the legacy name. A regular file must be the legacy file
    itself (hardlink) or a byte-for-byte copy. Anything else, a schema-1 best a resumed
    run wrote above all, is never treated as the alias (C1).
    """
    if path.is_symlink():
        return Path(os.readlink(path)).name == legacy.name
    if not (path.is_file() and legacy.is_file()):
        return False
    return os.path.samefile(path, legacy) or _same_bytes(path, legacy)


def _reads_as_v1(path: Path) -> bool:
    """Whether ``path`` is a file a run wrote (schema 1 or 2), which must not be overwritten."""
    try:
        meta = read_raw(path)["meta"]
    except Exception:  # any failure means "not a spectramr checkpoint", which is all we ask
        return False
    return isinstance(meta, dict) and meta.get("schema_version") in (1, 2)


def _classify_bests(plan: Plan, bests: list[Path]) -> None:
    has_best_source = any(role == "best" for _src, role in plan.sources)
    for path in bests:
        legacy = path.with_name(f"checkpoint_{path.name}")
        if is_alias_of(path, legacy):
            plan.aliases.append(path)
        elif not has_best_source:
            continue  # a converted run's best, beside legacy step files only
        elif _reads_as_v1(path):
            raise ValueError(
                f"{path.name}: a schema-1 best already exists beside the legacy best; "
                "converting would overwrite it or add an older second best. Nothing was "
                "converted; move one of them aside first."
            )
        else:
            raise ValueError(
                f"{path.name} is not the alias of {legacy.name}; nothing was converted"
            )


def _plan_deepspeed(ck: Path, plan: Plan) -> None:
    ds = ck / DEEPSPEED_DIR
    roots = sorted(p for p in ds.iterdir() if p.is_dir()) if ds.is_dir() else []
    plan.engine_roots = roots
    for root in roots:
        for tag in sorted(p for p in root.iterdir() if p.is_dir()):
            if m := _OLD_TAG.fullmatch(tag.name):
                plan.tag_renames.append((tag, root / native_tag(int(m["step"]))))
            elif not _V1_TAG.fullmatch(tag.name):
                plan.unknown_tags.append(tag)
        latest = root / "latest"
        if latest.is_file() and (m := _OLD_TAG.fullmatch(latest.read_text().strip())):
            plan.latest_rewrites.append((latest, native_tag(int(m["step"]))))


def plan_run(run_dir: Path) -> Plan:
    """Classify ``<run_dir>/checkpoints``.

    Raises:
        ValueError: A ``checkpoint_*`` file the converter does not recognise, or a tag
            rename whose target exists: converting around either would leave the run half
            in each schema, so the run is refused untouched.
    """
    plan = Plan()
    ck = run_dir / "checkpoints"
    if not ck.is_dir():
        return plan
    bests: list[Path] = []
    for path in sorted(ck.iterdir()):
        if path.name == STAGING_DIR:
            plan.stale_staging = path
        elif path.name.startswith("best."):
            bests.append(path)
        elif _BEST_SOURCE.fullmatch(path.name):
            plan.sources.append((path, "best"))
        elif _STEP_SOURCE.fullmatch(path.name):
            plan.sources.append((path, "step"))
        elif path.name in (SIDECAR, "manifest.json"):
            plan.leftovers.append(path)
    _classify_bests(plan, bests)
    _plan_deepspeed(ck, plan)
    unplanned = sorted(set(pre_v1_names(run_dir)) - plan.touched_names())
    if unplanned:
        raise ValueError(f"unrecognised pre-1.0 file(s) {unplanned}; nothing was converted")
    clashes = [str(new) for _old, new in plan.tag_renames if new.exists()]
    if clashes:
        raise ValueError(f"DeepSpeed tag(s) {clashes} already exist; nothing was converted")
    return plan


def multi_stage_note(run_dir: Path) -> str | None:
    """A report line when the run's resolved config names the multi-stage strategy.

    Pre-1.0 writers never saved stage weights, so such a run converts but its resume
    refuses the file (#2962); saying so here spares a confusing first resume.
    """
    path = run_dir / "resolved_config.json"
    try:
        training = json.loads(path.read_text()).get("training") or {}
    except (OSError, ValueError):
        return None
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.pipeline_strategy import (
        MultiTrainingStrategy,
    )
    from spectramr.infrastructure.training.strategy_factory import declared_strategy_class

    try:
        strategy_cls = declared_strategy_class({"training": training})
    except (ConfigurationError, ImportError):  # ImportError: an absent strategy plugin
        return None  # a strategy this tree cannot load; plan_run reports the run itself
    if strategy_cls is not None and issubclass(strategy_cls, MultiTrainingStrategy):
        return (
            "  note: a multi-stage run; pre-1.0 files hold no stage weights, so a resume "
            "from them refuses (#2962)."
        )
    return None
