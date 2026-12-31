"""Route -> its family and options, for the routes whose derivation takes the data block alone.

``build.datasets_section`` reads :data:`SPLIT_FAMILIES`; each value is the function the route's
plane shell calls, so the spec and the shell derive the options once.
"""

from __future__ import annotations

from spectramr.data.plane_spec.bart_options import bart_split
from spectramr.data.plane_spec.family_options import (
    flow_synthetic_split,
    m4raw_triplet_split,
    oracle_bssfp_split,
    pde_seed_stamp,
    pde_split_options,
)
from spectramr.data.plane_spec.ismrmrd_options import ismrmrd_split
from spectramr.data.plane_spec.noncartesian_options import noncartesian_split
from spectramr.data.plane_spec.scanner_twin_options import scanner_twin_split
from spectramr.data.plane_spec.solver_items_options import solver_items_split
from spectramr.data.plane_spec.synthetic_options import synthetic_split_options

SPLIT_FAMILIES = {
    "pde_synthetic": pde_split_options,
    "m4raw_triplet": m4raw_triplet_split,
    "oracle_bssfp": oracle_bssfp_split,
    "flow_synthetic": flow_synthetic_split,
    "synthetic": synthetic_split_options,
    "bart_kspace": bart_split,
    "ismrmrd_kspace": ismrmrd_split,
    "noncartesian_samples": noncartesian_split,
    "solver_items": solver_items_split,
    "scanner_twin": scanner_twin_split,
}

#: Routes whose derivation also takes ``run_seed`` (the split root, ``family_options.pde_run_seed``),
#: each mapped to the ``data_split.synthetic_draws`` stamp naming that root.
RUN_SEEDED = {"pde_synthetic": pde_seed_stamp}
