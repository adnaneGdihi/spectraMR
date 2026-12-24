"""Every constrained field in the reference template lists its real options.

``v1.0_reference.yaml`` is the file people copy. A value it advertises that the
schema rejects is worse than no documentation at all: it produces a config that
does not load, and the reader trusts the reference over the error.

That is not hypothetical. ``experiments/templates/categorical_values_reference.yaml``
is the hand-written catalogue this module exists to prevent a repeat of. It was
generated once, by hand, and never re-derived: on ``training_mode`` alone it
advertises three members the enum no longer has (``swarm_learning``,
``federated``, ``test_time_adaptation``) and omits six it does. Its header even
cites ``src/config/validation_constants.py`` — a path that stopped existing at
the 2026-05 ``src→spectramr`` refactor. Nothing failed when it rotted, because
nothing checked it.

So the option lists here are not maintained by hand either. They are compared,
per path, against the annotation the loader actually validates against, and the
four checks below are deliberately different shapes of the same question:

``test_option_lists_match_the_schema``
    a list that drifts is caught (the ``categorical_values_reference`` failure).
``test_every_constrained_field_is_documented``
    a field added WITHOUT documentation is caught. This is a full ratchet at
    complete, not a spot check — a new ``Literal`` field fails here on arrival.
``test_no_phantom_keys``
    a key the template declares that the schema has no field for. Note that
    ``extra="forbid"`` does NOT cover this: it protects live keys only, and the
    template's documentation is mostly COMMENTED. It also does not cover blocks
    that are ``extra="ignore"``, where a wrong key loads and does nothing.
``test_registry_pointers_resolve``
    for the fields whose value set is a registry rather than an annotation, the
    named symbol must still import. This is the exact failure the stale
    catalogue's header shows.

The parser is the load-bearing part and is written to one convention: a
commented key is ``# `` followed by the exact line it would be live. The comment
marker contributes NO depth — counting its two columns is what makes ``  # k:``
collide with ``    k:`` and silently reparent half a block.
"""

from __future__ import annotations

import importlib
import importlib.util
import re

import pytest

from spectramr.config.schemas.reference_template import OPT as _OPT
from spectramr.config.schemas.reference_template import (
    TEMPLATE,
    build_schema,
    parse_template,
)
from spectramr.config.schemas.reference_template import constrained as _constrained
from spectramr.config.schemas.reference_template import parse_values as _parse_values
from spectramr.config.settings import TrainingSettings

# `a/b/c.Symbol` -- a pointer written as a path rather than after "see".
_PATH_POINTER = re.compile(r"(?:[a-z_]+/)+[a-z_]+\.[A-Za-z_]\w*")

# Value sets that live in a registry, not in an annotation. Each maps the text
# the template points at to the symbol that must still exist.
_POINTERS = {
    "MODEL_REGISTRY": ("spectramr.models.registry", "MODEL_REGISTRY"),
    "TrainingStrategyFactory.STRATEGY_CLASS_PATHS": (
        "spectramr.infrastructure.training.strategy_factory",
        "TrainingStrategyFactory",
    ),
    "KANType": ("spectramr.config.schemas.enums", "KANType"),
    "INIT_SCHEME_REGISTRY": (
        "spectramr.models.initialization.schemes",
        "INIT_SCHEME_REGISTRY",
    ),
    # The template used to point at MaskType here. It now deliberately points
    # at the accelerator registry and says "NOT MaskType" -- the two vocabularies
    # overlap but are different sets -- so the pointer that must still resolve is
    # the registry. Replaced rather than deleted: dropping the entry would have
    # left the template's one live pointer unchecked.
    "infrastructure/physics/sampling/registry._ACCELERATOR_REGISTRY": (
        "spectramr.infrastructure.physics.sampling.registry",
        "_ACCELERATOR_REGISTRY",
    ),
}



@pytest.fixture(scope="module")
def schema() -> dict[str, dict]:
    return build_schema()


@pytest.fixture(scope="module")
def template() -> dict[str, dict]:
    return parse_template(TEMPLATE.read_text().splitlines())


# --------------------------------------------------------------------------
# the contracts
# --------------------------------------------------------------------------
def test_template_still_loads():
    """The premise of every other assertion here."""
    assert TrainingSettings.from_yaml(str(TEMPLATE)) is not None


def test_template_builds_its_loss_weight_table():
    """Loading is not training: the loss builder refuses a loss weighted twice, differently.

    The template weighted l1 and ssim on both image_losses and losses.reconstruction
    (10.0 vs 1.0, 0.0 vs 0.1), so a config copied from it loaded and then raised at
    LossBuilder construction.
    """
    from spectramr.models.losses.weights import build_loss_weight_table

    table = build_loss_weight_table(TrainingSettings.from_yaml(str(TEMPLATE)).losses)
    assert table["l1"].weight == 1.0 and table["ssim"].weight == 0.1


def test_option_lists_match_the_schema(schema, template):
    """Each '# options:' list equals the set the loader will accept.

    This is the ``categorical_values_reference.yaml`` failure mode: a list that
    was right once, drifted, and had nothing checking it.
    """
    wrong = []
    for path, entry in template.items():
        info = schema.get(path)
        if not info or not info["choices"]:
            continue
        got = _parse_values(entry["options"])
        assert got is not None, (
            f"{path} (line {entry['line']}) is a closed enum with no readable "
            f"'# options:' list. Every constrained field must carry one."
        )
        want = ([None] if info["optional"] else []) + list(info["choices"])
        if sorted(map(str, got)) != sorted(map(str, want)):
            wrong.append(
                f"  {path} (line {entry['line']})\n"
                f"    template: {sorted(map(str, got))}\n"
                f"    schema  : {sorted(map(str, want))}\n"
                f"    invented: {sorted(set(map(str, got)) - set(map(str, want)))}\n"
                f"    missing : {sorted(set(map(str, want)) - set(map(str, got)))}"
            )
    assert not wrong, "option lists disagree with the schema:\n" + "\n".join(wrong)


def test_every_constrained_field_is_documented(schema, template):
    """A full ratchet, not a sample: ALL of them present and annotated.

    Scoped to Enum/Literal on purpose. Adding one of those is adding a closed
    vocabulary, and a vocabulary nobody can discover is the reason the flags in
    ``metrics.compute_*`` went 144-deep before anyone counted.
    """
    constrained = _constrained(schema)
    missing = sorted(set(constrained) - set(template))
    assert not missing, (
        f"{len(missing)} constrained field(s) absent from the reference "
        f"template — a closed vocabulary nobody can find:\n  "
        + "\n  ".join(f"{p}: {constrained[p]['choices']}" for p in missing)
    )
    unannotated = sorted(p for p in constrained if _parse_values(template[p]["options"]) is None)
    assert not unannotated, "documented but with no readable '# options:' list:\n  " + "\n  ".join(
        f"{p} (line {template[p]['line']})" for p in unannotated
    )


def test_no_phantom_keys(schema, template):
    """Every key the template declares maps to a real field.

    ``extra="forbid"`` does not cover this. It sees LIVE keys only, and the
    documentation added for the optional blocks is commented; and it is not even
    in force everywhere, since blocks like ``DigitalTwinConfig`` are
    ``extra="ignore"``, where a wrong key loads and quietly does nothing.
    """
    # below a dict[...] field the keys are DATA, not schema
    dict_prefixes = tuple(p + "." for p, i in schema.items() if i["is_dict"])
    # consumed by the loader and folded onto run.config_version
    loader_keys = {"config_version"}
    phantom = sorted(
        p
        for p in template
        if p not in schema and p not in loader_keys and not p.startswith(dict_prefixes)
    )
    assert not phantom, "keys with no schema field behind them:\n  " + "\n  ".join(
        f"{p} (line {template[p]['line']}, live={template[p]['live']})" for p in phantom
    )


def test_every_top_level_block_is_documented(schema, template):
    """A block absent from the reference is a feature nobody knows exists."""
    tops = {p for p in schema if "." not in p}
    missing = sorted(tops - set(template))
    assert not missing, f"top-level blocks the reference never mentions: {missing}"


@pytest.mark.parametrize("text,target", sorted(_POINTERS.items()))
def test_registry_pointers_resolve(text, target):
    """A pointer to a registry must name something that still exists.

    The stale catalogue cites ``src/config/validation_constants.py``, a path
    retired by the ``src→spectramr`` refactor. A pointer is documentation too.
    """
    module_name, symbol = target
    assert TEMPLATE.read_text().count(text) >= 1, (
        f"pointer {text!r} is no longer in the template; drop it from _POINTERS"
    )
    module = importlib.import_module(module_name)
    assert hasattr(module, symbol), f"{module_name}.{symbol} no longer exists"


def test_every_pointer_is_registered():
    """A NEW ``see X`` pointer must be added to ``_POINTERS``, not just written.

    Without this the pointer leg has the opposite polarity to the options leg:
    it catches an entry that leaves the template, but a pointer someone adds
    later would go unchecked forever -- which is precisely how the stale
    catalogue came to cite a module path that no longer exists.

    Two phrasings, not one. The original scan required the literal word
    ``see``, so ``# options: the keys of infrastructure/physics/sampling.
    _ACCELERATOR_REGISTRY`` -- the template's only live pointer -- was invisible
    to it, and the entry that WAS registered had gone stale unnoticed. A gate is
    only a gate for the violation shape it has been watched to fail on.
    """
    seen = set()
    for line in TEMPLATE.read_text().splitlines():
        m = _OPT.search(line)
        if not m:
            continue
        body = m.group(1)
        if "see " in body:
            seen.add(body.split("see ", 1)[1].split(" (")[0].strip().rstrip("."))
        # A slashed module path with a dotted symbol, however the sentence is
        # worded around it.
        seen.update(_PATH_POINTER.findall(body))
    unregistered = sorted(
        s for s in seen if not any(s.startswith(k) or k.startswith(s) for k in _POINTERS)
    )
    assert not unregistered, (
        "'# options: see X' pointers with no _POINTERS entry, so nothing checks "
        f"that X still exists: {unregistered}"
    )
