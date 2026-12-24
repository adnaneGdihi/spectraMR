"""Metaclass that validates a concrete baseline adapter's declarations."""

from __future__ import annotations

from abc import ABCMeta


class _BaselineAdapterMeta(ABCMeta):
    """Check a subclass's declarations once its abstractness is actually known.

    ``__init_subclass__`` runs inside ``type.__new__``, which ``ABCMeta.__new__``
    calls *before* it computes ``__abstractmethods__`` -- and that name is a type
    slot rather than an inherited class attribute, so reading it there raises
    ``AttributeError`` and every "is this class abstract?" test answered no. The
    escape hatch for abstract intermediates was therefore unreachable, and the
    check fired on the classes it was written to skip (#2157).
    """

    def __new__(
        mcls,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, object],
        **kwargs: object,
    ) -> _BaselineAdapterMeta:
        cls = super().__new__(mcls, name, bases, namespace, **kwargs)
        if cls.__abstractmethods__:
            return cls
        validate = namespace.get("_validate_concrete_declarations") or getattr(
            cls, "_validate_concrete_declarations", None
        )
        if validate is not None:
            cls._validate_concrete_declarations()
        return cls
