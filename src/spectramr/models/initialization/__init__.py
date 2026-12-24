"""Config-driven weight initialisation (``model.initialization``).

Only the declarations are re-exported, so a block that imports them pulls in torch alone.
The initialiser lives in :mod:`.initializer`, the registries in :mod:`.schemes` and
:mod:`.targets`.
"""

from .protection import (
    builds_layers_lazily,
    init_protected_type,
    init_protection,
    kan_layer,
    mark_init_protected,
)

__all__ = [
    "builds_layers_lazily",
    "init_protected_type",
    "init_protection",
    "kan_layer",
    "mark_init_protected",
]
