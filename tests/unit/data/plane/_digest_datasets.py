"""The ``datasets`` digest section: the plane's sources over synthetic files and generated data,
one digest per source (its items in every precision mode, aliasing and refusals). Inputs live in
the ``_golden_ds_*`` modules, which the ``test_golden_ds_owner*.py`` files run through the owners;
``_digest_m4raw`` has no owner run (M4Raw's owner comparison is its parity tests)."""

from __future__ import annotations

import importlib

MODULES = (
    "_golden_ds_files",
    "_golden_ds_synth",
    "_golden_ds_nifti",
    "_golden_ds_misc",
    "_golden_ds_pairs",
    "_golden_ds_cine",
    "_golden_ds_qp",
    "_golden_ds_bart",
    "_digest_m4raw",
)


def datasets() -> dict[str, str]:
    from tests.unit.data.plane._digest import digest

    out = {}
    for name in MODULES:
        cases = importlib.import_module(f"tests.unit.data.plane.{name}").CASES
        for case, run in cases.items():
            out[f"datasets[{case}]"] = digest(run())
    return out
