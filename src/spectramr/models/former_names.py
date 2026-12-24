"""Model spellings that used to be registry keys and are now errors."""

from __future__ import annotations

# Former name -> what to write instead, frozen when the key was removed. Read ONLY
# to name the replacement in a not-registered error; never to resolve a name.
RETIRED_MODEL_NAMES: dict[str, str] = {
    "attention_unet": "configurable_unet with model_kwargs use_attention: true, attention_type: spatial",
    "unet_attention": "configurable_unet with model_kwargs use_attention: true, attention_type: spatial",
    # Three more names of RefinedKANUNet, retired 2026-12-01; kan_unet carries its capabilities.
    "enhanced_kan_unet": "kan_unet",
    "refined_kan_unet": "kan_unet",
    "kan_diffusion": "kan_unet",
}


def retired_model_hint(name: object) -> str:
    """`` '<name>' was retired; use <replacement>.`` for a retired name, else the empty string."""
    if isinstance(name, str) and name in RETIRED_MODEL_NAMES:
        return f" '{name}' was retired; use {RETIRED_MODEL_NAMES[name]}."
    return ""
