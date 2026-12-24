"""Node-local staging of the input files a run reads (``data.staging``).

Layout and guarantees (one module per concern in this package):

- ``layout``: per-user root ``<root>/<user>/spectramr_stage`` (0700), versioned copy names.
- ``transfer``: one copy per version, serialised by a per-file ``flock`` on ``<dest>.lock``.
- ``locks``: the shared/exclusive eviction lock, per-file copy locks, and per-set leases.
- ``evict``: LRU removal of sets no live job holds (shared files kept until unreferenced).
- ``background``: copies made while the run reads (``when: during``), in the loader's order.
- ``barrier``: rank rendezvous after the data build, on a gloo group with its own timeout.
- ``report``: per-call reports, stamped into the run provenance.

Contract: files that must sit side by side (a header next to its data, a coil-map tree, a nested
layout resolved by relative path) go through :func:`stage_tree`, which keeps their relative paths
in one versioned directory. Independent files go through :func:`stage_files`.

Each call holds one lease for its set until the process exits: one fd per call, not per file.
"""

from spectramr.data.staging.api import (
    stage_files,
    stage_index_records,
    stage_path_lists,
    stage_subtree,
    stage_tree,
)
from spectramr.data.staging.background import close as close_background
from spectramr.data.staging.barrier import barrier_after_staging, open_staging_group
from spectramr.data.staging.layout import StagingError, StagingNoSpaceError
from spectramr.data.staging.locks import leased_count, release_leases
from spectramr.data.staging.report import (
    StageReport,
    clear_recorded_reports,
    recorded_reports,
    staging_provenance,
)

__all__ = [
    "StageReport",
    "StagingError",
    "StagingNoSpaceError",
    "barrier_after_staging",
    "clear_recorded_reports",
    "close_background",
    "leased_count",
    "open_staging_group",
    "recorded_reports",
    "release_leases",
    "stage_files",
    "stage_index_records",
    "stage_path_lists",
    "stage_subtree",
    "stage_tree",
    "staging_provenance",
]
