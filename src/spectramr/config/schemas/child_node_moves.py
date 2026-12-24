"""The flat child mappings each framework wrapper replaced with a ``{type, params}`` node.

Frozen data read by ``scripts/migrations/migrate_child_node.py``. The relocation records
(``model_kwarg_child_records.CHILD_ENTRIES``) say *where* a legacy key moved; this table says
what becomes of each key *inside* the legacy mapping, so a migration accounts for every one.

A param fate is one of:

* ``params.<name>`` -- kept under the node's params with its standard name;
* ``owner:<path>`` -- the value already lives at ``<path>`` and must equal it there;
* ``intrinsic:<reason>`` -- the value is the child's only behaviour, so no knob exists;
* ``dead:<reason>`` -- nothing ever read it.

A key the table does not list is kept under params unchanged.
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["CHILD_NODE_MOVES", "FATE_KINDS", "ChildMove", "fate_kind"]

FATE_KINDS = ("params", "owner", "intrinsic", "dead")


class ChildMove(NamedTuple):
    """One legacy child mapping: its new slot, the type the old handler defaulted to, the fates."""

    slot: str
    default_type: str
    params: dict[str, str]


_MEDGS_FILTERED = (
    "MedGS (models/gaussian_splatting/medgs.py) takes only num_gaussians, volume_shape and "
    "poly_degree; the pre-#4439 factory filtered this key out (model_factory.py:312)"
)

#: ``(model_type values) -> {legacy child key: ChildMove}``.
CHILD_NODE_MOVES: dict[tuple[str, ...], dict[str, ChildMove]] = {
    ("pggs_pipeline",): {
        "pags_model": ChildMove(
            "pags",
            "physics_aware_gaussian_splatter",
            {
                # The real/imag pair is stacked by the pipeline, which declares it.
                "input_ch": "owner:model.in_channels",
                "output_ch": "owner:model.out_channels",
                "in_channels": "owner:model.in_channels",
                "out_channels": "owner:model.out_channels",
                "output_type": "intrinsic:MedGS is always a Gaussian cloud (medgs.py:19-27)",
                "embed_dim": f"dead:MedGS has no embedding; {_MEDGS_FILTERED}",
            },
        ),
        "lpd_model": ChildMove(
            "lpd",
            "latent_gaussian_diffusion",
            {
                "input_ch": "params.in_channels",
                "output_ch": "params.out_channels",
                "hidden_dim": "params.base_channels",
                "condition_on_mri": "params.conditional_translation",
            },
        ),
    },
}


def fate_kind(fate: str) -> str:
    """The kind of one fate string; raises on an unknown one."""
    kind = fate.split(".", 1)[0] if fate.startswith("params.") else fate.split(":", 1)[0]
    if kind not in FATE_KINDS:
        raise ValueError(f"unknown child-node fate {fate!r}; expected one of {FATE_KINDS}")
    return kind
