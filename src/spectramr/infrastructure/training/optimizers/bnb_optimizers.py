"""8-bit optimizers from ``bitsandbytes`` (Dettmers et al.).

**Registered unconditionally, construction raises when the extra is absent.**

Skipping registration when the dependency is missing would be the tempting
shortcut, and it is wrong: the name would vanish from ``list_available()``, and
the user would get ``Unknown optimizer: 'adamw8bit'`` — a message that
misdiagnoses a missing extra as a typo, and sends them to fix their YAML instead
of their environment.

Falling back to fp32 AdamW would be worse still. The 8-bit optimizer state *is*
the arm's memory claim; substituting a different optimizer would leave the run
reporting a memory and convergence profile that belongs to something else
(CLAUDE.md non-negotiable #3).

``params`` is declared explicitly on each registration rather than introspected,
because ``_Base`` differs by environment — the resolver's accepted-kwarg set must
not depend on whether the extra happens to be installed on the machine doing the
resolving.
"""

from __future__ import annotations

from typing import Any, ClassVar

from spectramr.infrastructure.training.optimizer_registry import register_optimizer

__all__ = ["Adam8bit", "AdamW8bit"]

_UNRESOLVED = object()
# Importing bitsandbytes costs ~1-1.5 s and every launch imports this module for
# registration, so the package is imported when an 8-bit optimizer is constructed.
_bnb: Any = _UNRESOLVED
HAVE_BITSANDBYTES: bool | None = None  # None until first resolution
_IMPORT_ERROR: Exception | None = None


def _resolve_bnb() -> Any:
    """Import bitsandbytes once; ``None`` when it cannot be imported."""
    global _bnb, _IMPORT_ERROR, HAVE_BITSANDBYTES
    if _bnb is _UNRESOLVED:
        try:  # pragma: no cover - environment dependent
            import bitsandbytes
        except Exception as exc:
            # Deliberately broad. A bitsandbytes wheel built for the wrong CUDA arch
            # raises RuntimeError/OSError at import, not ImportError; the arm must get
            # the install hint below, not an unrelated traceback.
            _bnb, _IMPORT_ERROR, HAVE_BITSANDBYTES = None, exc, False
        else:
            _bnb, HAVE_BITSANDBYTES = bitsandbytes, True
    return _bnb


def _install_hint(name: str) -> str:
    detail = f" (import failed: {_IMPORT_ERROR!r})" if _IMPORT_ERROR else ""
    return (
        f"optimizer_type '{name}' requires the [bnb] extra. Install with:\n"
        '    pip install -e ".[bnb]"\n'
        "Refusing to fall back to a 32-bit optimizer: the 8-bit state is the "
        "point of the arm, so substituting one would invalidate its memory and "
        f"convergence numbers.{detail}"
    )


_ADAM_PARAMS = frozenset({"lr", "betas", "eps", "weight_decay", "amsgrad"})


class _Deferred8bit:
    """Registered name whose construction returns the ``bitsandbytes.optim`` optimizer itself.

    ``__new__`` returns a foreign instance, so ``__init__`` is not re-run and the
    optimizer's runtime class is the bitsandbytes one, not this class.
    """

    _registry_name: ClassVar[str]
    _bnb_class_name: ClassVar[str]

    def __new__(cls, params: Any, **kwargs: Any) -> Any:
        bnb = _resolve_bnb()
        if bnb is None:
            raise ImportError(_install_hint(cls._registry_name))
        return getattr(bnb.optim, cls._bnb_class_name)(params, **kwargs)


@register_optimizer("adam8bit", params=_ADAM_PARAMS)
class Adam8bit(_Deferred8bit):
    """Resolves to ``bitsandbytes.optim.Adam8bit``; raises without the extra."""

    _registry_name = "adam8bit"
    _bnb_class_name = "Adam8bit"


@register_optimizer("adamw8bit", params=_ADAM_PARAMS)
class AdamW8bit(_Deferred8bit):
    """Resolves to ``bitsandbytes.optim.AdamW8bit``; raises without the extra."""

    _registry_name = "adamw8bit"
    _bnb_class_name = "AdamW8bit"
