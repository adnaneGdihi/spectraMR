"""Strategy spellings that used to be keys of ``STRATEGY_CLASS_PATHS`` and are now errors."""

from __future__ import annotations

# Former key -> canonical key, frozen when the key was removed (2026-11-27). Read ONLY to
# name the replacement in an unknown-strategy error; never to resolve a name.
RETIRED_STRATEGY_NAMES: dict[str, str] = {
    "operator_id": "operator_id_bch",
    "cycle_gan": "cyclegan",
    "noise_to_noise": "n2n",
    "self_supervised_reconstruction": "ssdu",
    "tto": "test_time_optimization",
    "cross_modal_diffusion": "x_diffusion",
    "privileged": "privileged_learning",
    "2d_to_3d": "slice_to_volume",
    "pnp_red": "pnp",
    "phys_eq_ssl": "physics_equivariant_ssl",
    "ib_bald": "ib_active_acquisition",
    "adaptation": "domain_adaptation",
    "3d_generation": "volumetric",
    "resetting_diffusion": "levy_diffusion",
    "caur": "concomitant_aware_recon",
    "flow_matching_pfode": "flow_matching",
    "test_time_adaptation": "test_time_optimization",
    "active_acquisition": "bald",
    "cold_diffusion": "diffusion",
    "kspace_cold_diffusion": "diffusion",
    "learnable_acquisition": "loupe",
}

# Former keys that pointed at the generic reconstruction class with no implementation behind
# them.
NEVER_IMPLEMENTED_STRATEGY_NAMES: frozenset[str] = frozenset(
    {"swarm", "swarm_learning", "dual_task", "hybrid", "mesh", "multi_task"}
)


# Former keys that trained nothing and are now checkpoint operations (2026-11-29): key -> operation.
OPERATION_REPLACED_STRATEGY_NAMES: dict[str, str] = {
    "phys_residual_conformal": "phys_residual_conformal",
    "equivariance_conformal": "equivariance_conformal",
}


# Keys that named a family of methods, not one method; the error lists the methods to pick from.
FAMILY_STRATEGY_NAMES: dict[str, str] = {
    "ssl": "ssl named a family; select the method: mae, dino, contrastive, jepa, ...",
}


def retirement_message(name: object) -> str | None:
    """The sentence naming what replaces a retired strategy key, or ``None`` for any other name."""
    if not isinstance(name, str):
        return None
    if name in RETIRED_STRATEGY_NAMES:
        return f"'{name}' was retired; use '{RETIRED_STRATEGY_NAMES[name]}'."
    if name in OPERATION_REPLACED_STRATEGY_NAMES:
        operation = OPERATION_REPLACED_STRATEGY_NAMES[name]
        return f"'{name}' is now checkpoint operation {operation}: spectramr checkpoint-op run <yaml>."
    if name in FAMILY_STRATEGY_NAMES:
        return FAMILY_STRATEGY_NAMES[name]
    if name in NEVER_IMPLEMENTED_STRATEGY_NAMES:
        return (
            f"'{name}' never had an implementation (it trained plain reconstruction); "
            "use 'reconstruction'."
        )
    return None
