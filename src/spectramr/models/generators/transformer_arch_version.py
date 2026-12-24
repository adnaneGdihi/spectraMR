"""Architecture version stamp for the token backbones (DiT, U-ViT, DiffiT, HAT, k-space AR/masked).

Version 2 merges the two domain views on one grid (``CrossDomainLift``), puts a
SiLU before every adaLN/FiLM projection, drops DiffiT's time-to-key term,
conditions every HAT block on the timestep with shifted windows and a
relative-position bias, and refits k-space position tables about the centre bin.
Some of those keep their state-dict keys and shapes, so an unversioned checkpoint
would load and run a different function; the stamp makes it fail by name.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from spectramr.domain.exceptions import ConfigurationError

TRANSFORMER_ARCH_VERSION = 2
TRANSFORMER_ARCH_VERSION_KEY = "transformer_arch_version"


def stamp_transformer_arch(module: nn.Module) -> None:
    """Register the version buffer and the hook that refuses a checkpoint of another version."""
    module.register_buffer(
        TRANSFORMER_ARCH_VERSION_KEY, torch.tensor(TRANSFORMER_ARCH_VERSION, dtype=torch.long)
    )
    module.register_load_state_dict_pre_hook(_refuse_other_version)


def _refuse_other_version(module: nn.Module, state_dict: dict, prefix: str, *args: Any) -> None:
    found = state_dict.get(prefix + TRANSFORMER_ARCH_VERSION_KEY)
    saved = 1 if found is None else int(found)
    if saved != TRANSFORMER_ARCH_VERSION:
        raise ConfigurationError(
            f"{type(module).__name__} checkpoint is token-backbone architecture v{saved}; "
            f"this build is v{TRANSFORMER_ARCH_VERSION}. The weights compute a different "
            "function under this architecture; retrain the arm."
        )
