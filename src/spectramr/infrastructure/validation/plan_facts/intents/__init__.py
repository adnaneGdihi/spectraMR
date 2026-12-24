"""The ``PLAN.bend`` intents, one module each; importing this package registers them.

``INTENTS`` is the rendering order, and the shared id interning follows it.
"""

import importlib

INTENTS = (
    "strategy_resolves_to_declared",
    "declared_losses_reach",
    "declared_metrics_measured",
    "noise_basis_matches_served_coils",
    "network_units_inverted_once_before_dc",
    "declared_dc_method_is_built_in_its_noise_basis",
    "declared_mask_family_is_built",
    "coil_maps_read_only_the_guaranteed_core",
    # C6
    "output_domain_decided_by_declaration",
    # C7
    "metric_transform_is_the_declared_one",
    # C8
    "declared_attention_is_built",
    # construct/model_kwarg_acceptance
    "declared_model_kwargs_reach_the_constructor",
)

for _module in INTENTS:
    importlib.import_module(f"{__name__}.{_module}")
