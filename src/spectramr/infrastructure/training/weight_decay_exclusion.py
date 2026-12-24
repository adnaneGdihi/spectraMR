"""Which parameters ``optimization.optimizer.weight_decay_exclude`` takes out of weight decay.

Decoupled weight decay pulls every parameter towards zero. For a norm scale, a bias, a
position table or a zero-initialised gate scalar that pull has no regularising meaning:
it shrinks a gain or switches a gate back off. The knob names categories of such
parameters; each optimizer group is split into the parameters it keeps decaying and a
sibling at ``weight_decay=0`` that otherwise copies the group, so a group's learning rate
(the attention-gamma ratio, the KAN ratios) survives the split.

A parameter lands in the first DECLARED category that fits, in this precedence order, so
declaring a subset never leaves out a parameter that a skipped category would have taken:

* ``gamma``: the attention residual scalars and every other single-element parameter
  (gate and scale scalars).
* ``position``: a parameter whose name has a ``pos`` or ``position`` token in its
  snake_case leaf (``pos_embed``, ``relative_position_bias_table``, ``line_pos``), a
  ``mask_token`` leaf, and every direct parameter of a module whose class declares
  ``weight_decay_category = "position"`` (the learned position tables).
* ``bias``: a parameter whose leaf name has a ``bias`` token (``bias``, ``bias_real``).
* ``norm``: every parameter of a torch normalisation layer, and any other 1-D parameter
  not named as a bias (the timm convention). The second set includes model content such as
  per-channel scales, Mamba ``D`` and, when ``position`` is not declared, 1-D mask tokens,
  so the record counts the two apart as ``norm_layer`` and ``one_dim``.

A module class may declare ``weight_decay_category`` naming one of the categories; it
claims the parameters registered directly on that module, not those of its children.

Weights with two or more dimensions keep their decay. The record of what moved is set
on the model as ``weight_decay_exclusion_record`` and stamped into run provenance.
"""

from __future__ import annotations

from typing import Any, get_args

from torch import nn

from spectramr.config.schemas.optimization import WeightDecayExcludeCategory
from spectramr.core.module_utils import unwrap_model

#: The schema's closed vocabulary, in precedence order; the schema validates declared values.
WEIGHT_DECAY_EXCLUDE_CATEGORIES: tuple[str, ...] = get_args(WeightDecayExcludeCategory)

#: The key the record is stamped under, inside ``provenance["model"]``.
WEIGHT_DECAY_EXCLUSION_PROVENANCE_KEY = "weight_decay_exclusion"

_NORM_TYPES: tuple[type[nn.Module], ...] = (
    nn.modules.batchnorm._NormBase,
    nn.LayerNorm,
    nn.GroupNorm,
    nn.LocalResponseNorm,
    *((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ()),
)


def _tokens(leaf: str) -> set[str]:
    return set(leaf.lower().split("_"))


def _declared_category(module: nn.Module) -> str | None:
    declared = getattr(type(module), "weight_decay_category", None)
    if declared is not None and declared not in WEIGHT_DECAY_EXCLUDE_CATEGORIES:
        raise ValueError(
            f"{type(module).__name__}.weight_decay_category={declared!r} is not one of "
            f"{list(WEIGHT_DECAY_EXCLUDE_CATEGORIES)}."
        )
    return declared


def classify_parameters(
    model: nn.Module, categories: tuple[str, ...] = WEIGHT_DECAY_EXCLUDE_CATEGORIES
) -> dict[int, str]:
    """``id(param) -> record label`` for every trainable parameter in one of *categories*.

    The label is the category, except that ``norm`` is reported as ``norm_layer`` or
    ``one_dim`` so the record does not call model content a norm parameter.
    """
    from spectramr.models.generators.attention_gamma_groups import attention_gammas

    gamma_ids = {id(p) for p in attention_gammas(model)}
    order = [c for c in WEIGHT_DECAY_EXCLUDE_CATEGORIES if c in set(categories)]
    found: dict[int, str] = {}
    for module in model.modules():
        is_norm = isinstance(module, _NORM_TYPES)
        declared = _declared_category(module)
        for leaf, param in module.named_parameters(recurse=False):
            if not param.requires_grad or id(param) in found:
                continue
            tokens = _tokens(leaf)
            fits = {
                "gamma": id(param) in gamma_ids or param.numel() == 1,
                "position": bool(tokens & {"pos", "position"}) or leaf == "mask_token",
                "bias": "bias" in tokens,
                "norm": is_norm or (param.ndim == 1 and "bias" not in tokens),
            }
            if declared is not None:
                fits[declared] = True
            hit = next((c for c in order if fits[c]), None)
            if hit == "norm":
                hit = "norm_layer" if is_norm else "one_dim"
            if hit is not None:
                found[id(param)] = hit
    return found


def apply_weight_decay_exclusion(
    params: Any,
    model: nn.Module,
    categories: tuple[str, ...],
    default_weight_decay: float,
) -> list[dict[str, Any]]:
    """Split each group of *params* into its decayed part and a ``weight_decay=0`` sibling.

    *params* is a list of group dicts or a flat iterable of parameters (one group).
    *categories* were validated by the schema. A group already at ``weight_decay=0`` is
    left whole. Group dicts gain no new keys, so the DeepSpeed CPU-Adam rebuild maps them
    unchanged. Raises when the categories match no trainable parameter, since the knob
    would then do nothing.
    """
    groups = list(params)
    if groups and not isinstance(groups[0], dict):
        groups = [{"params": groups}]
    category_of = classify_parameters(model, categories)
    if not category_of:
        raise ValueError(
            f"optimization.optimizer.weight_decay_exclude={list(categories)} matches no "
            "trainable parameter of the model; the knob would change nothing."
        )

    labels = [c for c in categories if c != "norm"]
    if "norm" in categories:
        labels += ["norm_layer", "one_dim"]
    moved = dict.fromkeys(labels, 0)
    matched = dict.fromkeys(labels, 0)
    out: list[dict[str, Any]] = []
    for group in groups:
        members = list(group["params"])
        decayed = [p for p in members if id(p) not in category_of]
        excluded = [p for p in members if id(p) in category_of]
        for p in excluded:
            matched[category_of[id(p)]] += p.numel()
        if not excluded or float(group.get("weight_decay", default_weight_decay)) == 0.0:
            out.append({**group, "params": members})
            continue
        for p in excluded:
            moved[category_of[id(p)]] += p.numel()
        if decayed:
            out.append({**group, "params": decayed})
        out.append({**group, "params": excluded, "weight_decay": 0.0})

    unwrap_model(model).weight_decay_exclusion_record = {
        "categories": list(categories),
        "matched_numel": matched,
        "moved_to_zero_decay_numel": moved,
        "n_groups": len(out),
    }
    return out


__all__ = [
    "WEIGHT_DECAY_EXCLUDE_CATEGORIES",
    "WEIGHT_DECAY_EXCLUSION_PROVENANCE_KEY",
    "apply_weight_decay_exclusion",
    "classify_parameters",
]
