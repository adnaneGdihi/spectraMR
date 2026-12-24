"""An ablation arm differs from its baseline in the knob it names, and in nothing else that confounds it.

geomamba_ulf on 2026-09-03: every ablation shared v0's loss weights (the two
topology ablations were v0 re-run under another name) and differed from v0 in
the rotation augmentation and the early-stopping block instead (#17, one knob
per comparison). The rule is corpus-wide and pinned here with planted pairs.

An ablation is an arm whose ``metadata.role`` (or ``metadata.tags.role``) is
``ablation`` and whose ``metadata.baseline`` (or ``metadata.tags.baseline``)
resolves to a sibling by ``metadata.name`` or file stem -- the same resolution
``tests/unit/config/test_inprogress_baseline_resolves.py`` applies. A baseline
that resolves to nothing is that test's finding, not this one's.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from tests.utils.corpus import tracked_yamls  # noqa: E402

#: Blocks whose difference between an ablation and its baseline is a confound
#: unless the ablation says it is the knob (``metadata.tags.ablated_component``).
_CONFOUND_BLOCKS = (("data", "augmentation"), ("early_stopping",), ("optimization",))
#: Blocks in which a real ablation shows its knob. The undersampling mask is the
#: measurement itself, so a mask ablation's knob lives there.
_SUBSTANTIVE_BLOCKS = ("losses", "model", "training", "physics", "data", "undersampling")
#: The training seed: the knob of a seed replicate.
_SEED = ("run", "seed")
#: The checkpoint selector. An arm may select on another metric than its baseline
#: only when ``metadata.tags.selector_differs`` says why; nothing else is excused.
_SELECTOR = ("early_stopping", "metric")
_SELECTOR_TAG = "selector_differs"


def _get(d: dict, path: tuple[str, ...]):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _normalised(doc: dict, names: set[str]) -> dict:
    """The document without metadata and without the strings that carry its own name."""

    def walk(v):
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items() if k != "metadata"}
        if isinstance(v, list):
            return [walk(x) for x in v]
        if isinstance(v, str) and any(n and n in v for n in names):
            return "<NAME>"
        return v

    return walk(doc)


def ablation_defects(ablation: dict, baseline: dict, names: set[str]) -> list[str]:
    """The findings for one (ablation, baseline) pair; empty when the pair is one-knob."""
    a = _normalised(ablation, names)
    b = _normalised(baseline, names)
    out: list[str] = []
    if json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str):
        return ["identical to its baseline outside metadata: the same experiment twice"]
    tags = (ablation.get("metadata") or {}).get("tags") or {}
    knob = str(tags.get("ablated_component") or "")
    if _SELECTOR_TAG in tags:
        reason = tags[_SELECTOR_TAG]
        if not isinstance(reason, str) or not reason.strip():
            out.append(f"metadata.tags.{_SELECTOR_TAG} must be a written reason")
        elif _get(a, _SELECTOR) == _get(b, _SELECTOR):
            out.append(
                f"metadata.tags.{_SELECTOR_TAG} is stale: the arm selects on the "
                f"baseline's metric ({_get(a, _SELECTOR)!r})"
            )
        else:
            a, b = _without_selector(a), _without_selector(b)
    # ``data`` is substantive AND holds the augmentation confound, so the confound
    # sub-blocks are stripped from the substantive view: an ablation that differs
    # from its baseline in augmentation alone is the same experiment, not a knob --
    # unless its ablated_component names that block.
    sa, sb = _substantive_view(a), _substantive_view(b)
    substantive = [blk for blk in _SUBSTANTIVE_BLOCKS if sa[blk] != sb[blk]]
    named = [p for p in _CONFOUND_BLOCKS if p[-1] in knob and _get(a, p) != _get(b, p)]
    # A seed replicate's one knob is the training seed, which lives in no substantive block.
    reseeded = _get(a, _SEED) != _get(b, _SEED)
    if not substantive and not named and not reseeded:
        out.append(
            "differs from its baseline in no substantive block "
            "(losses/model/training/physics/data/undersampling) "
            "and in no block its ablated_component names"
        )
    for path in _CONFOUND_BLOCKS:
        if _get(a, path) != _get(b, path) and path[-1] not in knob:
            out.append(
                f"{'.'.join(path)} differs from the baseline's while the ablated component "
                f"is {knob!r}"
            )
    return out


def _without_selector(doc: dict) -> dict:
    """The document with the checkpoint-selection metric removed, and nothing else."""
    block = doc.get(_SELECTOR[0])
    if not isinstance(block, dict):
        return doc
    return {**doc, _SELECTOR[0]: {k: v for k, v in block.items() if k != _SELECTOR[1]}}


def _substantive_view(doc: dict) -> dict:
    """The substantive blocks with the confound sub-blocks removed from them."""
    view: dict = {}
    for blk in _SUBSTANTIVE_BLOCKS:
        v = doc.get(blk)
        if isinstance(v, dict):
            v = {k: x for k, x in v.items() if (blk, k) not in _CONFOUND_BLOCKS}
        view[blk] = v
    return view


def _arm_id(path: Path) -> str:
    parts = path.parts
    return "/".join(parts[parts.index("inprogress") + 1 :]) if "inprogress" in parts else path.name


def _corpus() -> tuple[dict[Path, dict], dict[str, Path]]:
    docs: dict[Path, dict] = {}
    by_name: dict[str, Path] = {}
    for path in tracked_yamls("experiments/inprogress"):
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:
            continue  # malformed YAML is a different test's concern
        if not isinstance(doc, dict):
            continue
        docs[path] = doc
        md = doc.get("metadata")
        if isinstance(md, dict) and md.get("name"):
            by_name.setdefault(str(md["name"]), path)
        by_name.setdefault(path.stem, path)
    return docs, by_name


def _pairs() -> list:
    docs, by_name = _corpus()
    out = []
    for path, doc in docs.items():
        md = doc.get("metadata")
        if not isinstance(md, dict):
            continue
        tags = md.get("tags") if isinstance(md.get("tags"), dict) else {}
        if (tags.get("role") or md.get("role")) != "ablation":
            continue
        base = md.get("baseline") or tags.get("baseline")
        if not isinstance(base, str):
            continue
        bpath = by_name.get(base) or by_name.get(base.removesuffix(".yaml"))
        if bpath is not None and bpath != path:
            out.append(pytest.param(path, bpath, id=_arm_id(path)))
    return out


_PAIRS = _pairs()


@pytest.mark.skipif(not _PAIRS, reason="no ablation arm names a resolvable baseline")
@pytest.mark.parametrize(("ablation_path", "baseline_path"), _PAIRS)
def test_every_ablation_is_one_knob_against_its_baseline(
    ablation_path: Path, baseline_path: Path
) -> None:
    ablation = yaml.safe_load(ablation_path.read_text(encoding="utf-8"))
    baseline = yaml.safe_load(baseline_path.read_text(encoding="utf-8"))
    names = {ablation_path.stem, baseline_path.stem}
    for doc in (ablation, baseline):
        md = doc.get("metadata") or {}
        if isinstance(md, dict) and md.get("name"):
            names.add(str(md["name"]))
    assert ablation_defects(ablation, baseline, names) == []


# ---------------------------------------------------------------------------
# Planted pairs: one per shape the rule can take (non-negotiable 15)
# ---------------------------------------------------------------------------

_PLANTED = "planted_abl_arm"


def _arm(losses, aug=None, es=None, knob="x"):
    return {
        "metadata": {"name": _PLANTED, "tags": {"role": "ablation", "ablated_component": knob}},
        "losses": {"image_losses": losses},
        "model": {"model_type": "m"},
        "training": {"output_dir": f"results/{_PLANTED}"},
        "data": {"augmentation": aug or {"enabled": False}},
        "early_stopping": es or {"enabled": False},
    }


def test_planted_identical_pair_is_the_same_experiment_twice() -> None:
    """Planted violation: geomamba's abl_ph_active against v0 before 2026-09-03."""
    a = _arm([{"name": "l1", "weight": 10.0}, {"name": "cubical_ph_w2", "weight": 1.0}])
    b = _arm([{"name": "l1", "weight": 10.0}, {"name": "cubical_ph_w2", "weight": 1.0}])
    assert ablation_defects(a, b, {_PLANTED}) == [
        "identical to its baseline outside metadata: the same experiment twice"
    ]


def test_planted_confound_is_named() -> None:
    """Planted violation: the knob is the PH term, but the augmentation differs too."""
    a = _arm(
        [{"name": "l1", "weight": 10.0}],
        aug={"enabled": True, "enable_rotation": True},
        knob="cubical_ph_w2",
    )
    b = _arm(
        [{"name": "l1", "weight": 10.0}, {"name": "cubical_ph_w2", "weight": 1.0}],
        aug={"enabled": False},
    )
    defects = ablation_defects(a, b, {_PLANTED})
    assert any(d.startswith("data.augmentation differs") for d in defects)
    assert not any("early_stopping" in d for d in defects)


def test_planted_early_stopping_confound_is_named() -> None:
    a = _arm(
        [{"name": "l1", "weight": 10.0}], es={"enabled": True, "patience": 5}, knob="cubical_ph_w2"
    )
    b = _arm([{"name": "l1", "weight": 10.0}, {"name": "cubical_ph_w2", "weight": 1.0}])
    assert any(d.startswith("early_stopping differs") for d in ablation_defects(a, b, {_PLANTED}))


def test_planted_no_substantive_difference_is_named() -> None:
    """Planted violation: only a confound block differs -- a knob nobody named."""
    a = _arm([{"name": "l1", "weight": 10.0}], es={"enabled": True, "patience": 5})
    b = _arm([{"name": "l1", "weight": 10.0}])
    defects = ablation_defects(a, b, {_PLANTED})
    assert any(d.startswith("differs from its baseline in no substantive block") for d in defects)


def test_planted_augmentation_only_difference_is_the_same_experiment() -> None:
    """Planted violation: only data.augmentation differs and nothing names it -- the
    shape the committed geomamba ablations had against v0 (weights aside)."""
    a = _arm([{"name": "l1", "weight": 10.0}], aug={"enabled": True}, knob="cubical_ph_w2")
    b = _arm([{"name": "l1", "weight": 10.0}], aug={"enabled": False})
    defects = ablation_defects(a, b, {_PLANTED})
    assert any(d.startswith("differs from its baseline in no substantive block") for d in defects)
    assert any(d.startswith("data.augmentation differs") for d in defects)


def test_a_one_knob_pair_passes() -> None:
    a = _arm([{"name": "l1", "weight": 10.0}], knob="cubical_ph_w2")
    b = _arm([{"name": "l1", "weight": 10.0}, {"name": "cubical_ph_w2", "weight": 1.0}])
    assert ablation_defects(a, b, {_PLANTED}) == []


def test_a_named_confound_block_is_the_knob() -> None:
    """An augmentation ablation may differ in data.augmentation: it says so."""
    a = _arm([{"name": "l1", "weight": 10.0}], aug={"enabled": True}, knob="augmentation")
    b = _arm([{"name": "l1", "weight": 10.0}], aug={"enabled": False})
    assert ablation_defects(a, b, {_PLANTED}) == []


def test_names_do_not_count_as_a_difference() -> None:
    a = _arm([{"name": "l1", "weight": 10.0}])
    a["training"]["output_dir"] = "results/abl_x"
    b = _arm([{"name": "l1", "weight": 10.0}])
    b["training"]["output_dir"] = "results/base_y"
    assert ablation_defects(a, b, {_PLANTED, "abl_x", "base_y"})[0].startswith("identical")


def test_an_undersampling_ablation_is_one_knob() -> None:
    """Only the mask differs: relaunch_c0's mask_random against C0."""
    a = _arm([{"name": "l1", "weight": 10.0}])
    a["undersampling"] = {"acceleration_type": "random", "allow_non_acquirable_mask": True}
    b = _arm([{"name": "l1", "weight": 10.0}])
    b["undersampling"] = {"acceleration_type": "density_nested", "mask_direction": "vertical"}
    assert ablation_defects(a, b, {_PLANTED}) == []


def test_a_seed_replicate_is_one_knob() -> None:
    """Only run.seed differs: the replicate measures the seed-to-seed spread."""
    a = _arm([{"name": "l1", "weight": 10.0}])
    a["run"] = {"seed": 43}
    b = _arm([{"name": "l1", "weight": 10.0}])
    b["run"] = {"seed": 42}
    assert ablation_defects(a, b, {_PLANTED}) == []


def test_planted_seed_replicate_with_a_confound_is_named() -> None:
    """Planted violation: a new seed does not excuse a second difference."""
    a = _arm([{"name": "l1", "weight": 10.0}], es={"enabled": True, "patience": 5})
    a["run"] = {"seed": 43}
    b = _arm([{"name": "l1", "weight": 10.0}])
    b["run"] = {"seed": 42}
    assert any(d.startswith("early_stopping differs") for d in ablation_defects(a, b, {_PLANTED}))


def _selector_pair(declared: object = None, base_metric: str = "val_hfen", patience: int = 14):
    a = _arm([{"name": "l1", "weight": 10.0}], es={"enabled": True, "metric": "val_guarded_hfen"})
    b = _arm(
        [{"name": "l1", "weight": 10.0}, {"name": "cubical_ph_w2", "weight": 1.0}],
        es={"enabled": True, "metric": base_metric},
    )
    a["early_stopping"]["patience"] = 14
    b["early_stopping"]["patience"] = patience
    if declared is not None:
        a["metadata"]["tags"][_SELECTOR_TAG] = declared
    return a, b


def test_a_declared_selector_difference_is_accepted() -> None:
    a, b = _selector_pair(declared="trips the 32x guard")
    assert ablation_defects(a, b, {_PLANTED}) == []


def test_planted_undeclared_selector_difference_is_named() -> None:
    """Planted violation: the selection metric differs and the arm does not say so."""
    a, b = _selector_pair()
    assert any(d.startswith("early_stopping differs") for d in ablation_defects(a, b, {_PLANTED}))


def test_planted_declared_selector_does_not_excuse_a_second_difference() -> None:
    """Planted violation: the declaration covers the metric, not the patience."""
    a, b = _selector_pair(declared="trips the 32x guard", patience=5)
    assert any(d.startswith("early_stopping differs") for d in ablation_defects(a, b, {_PLANTED}))


def test_planted_stale_selector_declaration_is_named() -> None:
    """Planted violation: the arm declares a difference it no longer has."""
    a, b = _selector_pair(declared="trips the 32x guard", base_metric="val_guarded_hfen")
    assert any("is stale" in d for d in ablation_defects(a, b, {_PLANTED}))


@pytest.mark.parametrize("reason", ["", "   ", True])
def test_planted_selector_declaration_without_a_reason_is_named(reason: object) -> None:
    """Planted violation: the declaration must carry its reason, not a flag."""
    a, b = _selector_pair(declared=reason)
    defects = ablation_defects(a, b, {_PLANTED})
    assert any("must be a written reason" in d for d in defects)
    assert any(d.startswith("early_stopping differs") for d in defects)
