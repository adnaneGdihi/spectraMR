"""Every public option of the library's twin is set by a configuration or listed with its reason.

What it sees: a public function or option that this package never names or never sets to anything but a
constant. What it cannot see: a ``**mapping`` is taken to hold every key that the twin's schemas or
this package's dictionaries spell, so an option that shares its name with another key passes.
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from tests.architecture._twin_reach import config_fields, public_options, read_sources, unreached
from tests.architecture._twin_reach_table import UNREACHED

SRC = Path(__file__).resolve().parents[2] / "src" / "spectramr"
ENTRIES = [entry for entries in UNREACHED.values() for entry in entries]


@pytest.fixture(scope="module")
def missing() -> list[str]:
    library = pytest.importorskip("spectramr_io")
    texts = (path.read_text() for path in sorted(SRC.rglob("*.py")))
    code = read_sources(texts, config_fields(ScannerTwinConfigSchema))
    options = public_options(Path(library.__file__).parent)
    assert len(options) > 150, "the library's modules were not found"
    return unreached(options, code)


def test_every_option_is_set_or_listed_with_its_reason(missing):
    new = [name for name in missing if not any(fnmatchcase(name, entry) for entry in ENTRIES)]
    assert not new, (
        "options of spectramr_io that no configuration reaches; give each a field in "
        f"data.scanner_twin, or a reason in _twin_reach_table.py: {new}"
    )


def test_no_entry_outlives_what_it_excuses(missing):
    stale = [entry for entry in ENTRIES if not any(fnmatchcase(name, entry) for name in missing)]
    assert not stale, f"these are set by now, or gone from the library: {stale}"
    assert len(ENTRIES) == len(set(ENTRIES))


_LIBRARY = """
__all__ = ["Medium", "scan", "unused"]
class Medium:
    eps_r: float = 1.0
    sigma: float = 0.0
def scan(maps, *, te_ms, dwell_us=1, shim=2): ...
def unused(gain): ...
def _private(hidden): ...
"""


@pytest.mark.parametrize(
    ("code", "fields", "want"),
    [
        # Set by keyword, by position and through a mapping whose key a schema spells.
        ("lib.scan(m, te_ms=row.te, dwell_us=d, shim=s); lib.Medium(e, sigma=s); lib.unused(g)", (), []),
        ("lib.scan(m, **row); lib.Medium(**row); lib.unused(g)", ("te_ms", "dwell_us", "shim", "eps_r", "sigma"), []),
        ("lib.scan(m, **{'te_ms': t, 'shim': s}, dwell_us=d); lib.Medium(e, s); partial(lib.unused, g)", (), []),
        ("lib.scan(m, te_ms=t, dwell_us=d, shim=s); replace(lib.Medium(e), sigma=s); lib.unused(g)", (), []),
        # One planted violation per shape: an option left out, one fixed at a constant, a mapping
        # whose keys nothing spells, a function nobody calls.
        ("lib.scan(m, te_ms=t, dwell_us=d); lib.Medium(e, s); lib.unused(g)", (), ["scanner_x.scan.shim"]),
        ("lib.scan(m, te_ms=t, dwell_us=d, shim=2); lib.Medium(e, s); lib.unused(g)", (), ["scanner_x.scan.shim"]),
        ("lib.scan(m, te_ms=t, dwell_us=d, shim=2, **row); lib.Medium(e, s); lib.unused(g)", ("shim",), ["scanner_x.scan.shim"]),
        ("lib.scan(m, te_ms=t, dwell_us=d, **row); lib.Medium(e, s); lib.unused(g)", ("te",), ["scanner_x.scan.shim"]),
        ("lib.scan(m, te_ms=t, dwell_us=d, shim=s); lib.Medium(e, s); unused = 1", (), ["scanner_x.unused"]),
        ("lib.scan(m, te_ms=t, dwell_us=d, shim=s); lib.Medium(e); lib.unused(g)", (), ["scanner_x.Medium.sigma"]),
    ],
)  # fmt: skip
def test_a_planted_option_is_found_by_name(tmp_path, code, fields, want):
    (tmp_path / "scanner_x.py").write_text(_LIBRARY)
    (tmp_path / "scanner_x_entries.py").write_text(_LIBRARY)  # kernels are not looked at
    (tmp_path / "nufft.py").write_text(_LIBRARY)  # nor is what is not the twin's
    assert unreached(public_options(tmp_path), read_sources([code], fields)) == want


def test_a_new_module_that_builds_on_the_twin_is_looked_at(tmp_path):
    text = "from spectramr_io.{} import scan\n" + _LIBRARY
    (tmp_path / "echo_film.py").write_text(text.format("scanner_x"))
    (tmp_path / "resample.py").write_text(text.format("nufft"))
    assert {name.split(".")[0] for name in public_options(tmp_path)} == {"echo_film"}
