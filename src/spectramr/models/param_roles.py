"""Parameter roles: a registered name for a tuple of module classes (SPEC-LIFECYCLE-001 F1).

A role selects every parameter under a module that is an instance of one of its classes. A class
may declare ``ROLE_PARAMS`` (names of its own direct parameters) to narrow that to the adapter
tensors only, which is how ``lora`` leaves the frozen base weight out.
"""

from torch import nn

__all__ = ["register_param_role", "registered_param_roles", "resolve_param_role"]

#: Role names are fixed up front so an unknown spelling raises even before the classes import.
_ROLES: dict[str, list[type]] = {name: [] for name in ("linear", "conv", "norm", "lora", "film")}


def register_param_role(name: str):
    """Class decorator that files the decorated class under role ``name`` (idempotent).

    SPEC-LIFECYCLE-001 F1. Cost class: host-side, import time.
    """

    def _register(cls: type) -> type:
        classes = _ROLES.setdefault(name, [])
        if cls not in classes:
            classes.append(cls)
        return cls

    return _register


def registered_param_roles() -> tuple[str, ...]:
    """Sorted registered role names. SPEC-LIFECYCLE-001 F1."""
    return tuple(sorted(_ROLES))


def resolve_param_role(name: str) -> tuple[type, ...]:
    """Module classes of role ``name``; an unknown role raises listing the registered ones.

    SPEC-LIFECYCLE-001 F1. Cost class: host-side, once per run.
    """
    if name not in _ROLES:
        raise ValueError(f"unknown parameter role {name!r}; registered: {list(registered_param_roles())}")
    return tuple(_ROLES[name])


for _cls in (nn.Linear,):
    register_param_role("linear")(_cls)
for _cls in (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d):
    register_param_role("conv")(_cls)
for _cls in (nn.modules.batchnorm._NormBase, nn.GroupNorm, nn.LayerNorm):
    register_param_role("norm")(_cls)
