"""The surface of ``spectramr_io`` that spectramr depends on exists on the installed wheel.

Every symbol tuple a selector guards, and the names called without a guard, are checked against
the installed extension, so a rename in spectramr_io fails here and not at the first batch.
"""

from __future__ import annotations

import ast
import importlib
from importlib.metadata import version
from pathlib import Path

import pytest

from spectramr.core import native_extension

_GUARDED = [
    ("spectramr.data.plane._native", "_REQUIRED"),
    ("spectramr.data.plane_spec.validate", "_REQUIRED"),
    ("spectramr.data.readers.headers", "HEADER_SYMBOLS"),
    ("spectramr.infrastructure.physics.nufft._native_backend", "_SYMBOLS"),
    ("spectramr.infrastructure.physics.nufft._cuda_backend", "_SYMBOLS"),
    ("spectramr.infrastructure.inference.sliding_window", "_SYMBOLS"),
    ("spectramr.infrastructure.physics.native_noise_fit", "_SYMBOLS"),
    ("spectramr.infrastructure.physics.native_csm", "_SYMBOLS"),
    ("spectramr.data.nex_averaging", "_SYMBOLS"),
    ("spectramr.data.builders.multi_domain_loaders", "_SYMBOLS"),
]
# Called by name where no tuple guards them.
_UNGUARDED = (
    "set_quantile_rank_rule",
    "reader_cache_configure",
    "CovarianceSettingsMismatch",
)
_POISSON = ("poisson_disc", "poisson_radius", "poisson_masks")
# (function, keyword) the callers pass by name.
_KEYWORDS = (("dicom_elements", "force"), ("read_nifti", "dtype"))


@pytest.mark.parametrize(("module", "attr"), _GUARDED)
def test_every_guarded_symbol_exists_on_the_installed_extension(module: str, attr: str) -> None:
    symbols = getattr(importlib.import_module(module), attr)
    missing = [name for name in symbols if not hasattr(native_extension.spectramr_io, name)]
    assert not missing, f"{module}.{attr} names symbols the wheel lacks: {missing}"


def test_the_reader_backend_symbols_exist_on_the_installed_extension() -> None:
    from spectramr.data.readers.native import required_symbols

    missing = [n for n in required_symbols() if not hasattr(native_extension.spectramr_io, n)]
    assert not missing, missing


def test_the_unguarded_calls_exist_on_the_installed_extension() -> None:
    missing = [n for n in _UNGUARDED if not hasattr(native_extension.spectramr_io, n)]
    assert not missing, missing


@pytest.mark.parametrize(("name", "keyword"), _KEYWORDS)
def test_the_extension_function_takes_the_keyword_the_callers_pass(name: str, keyword: str) -> None:
    import inspect

    fn = getattr(native_extension.spectramr_io, name)
    assert keyword in inspect.signature(fn).parameters


def test_the_window_orchestration_is_the_submodule_the_stitch_loads() -> None:
    from spectramr.infrastructure.inference.sliding_window import _window as mod

    assert callable(mod.sliding_window_inference) and callable(mod.sliding_window_inference_2d)


def test_the_noise_fit_submodule_is_what_the_fit_and_store_load() -> None:
    from spectramr.infrastructure.physics.native_noise_fit import noise_fit

    mod = noise_fit
    assert all(
        callable(getattr(mod, n))
        for n in ("fit_scan_covariance", "read_covariances", "write_covariances")
    )
    assert issubclass(mod.NonBandSupportError, ValueError)


def test_the_csm_submodules_are_what_the_coil_maps_load() -> None:
    from spectramr.infrastructure.physics import native_csm

    assert callable(native_csm._csm.estimate_csm_power_iter)
    assert callable(native_csm._calibrated.estimate_smaps_calibrated)
    assert callable(native_csm._file.read_maps)


def test_the_nex_module_is_what_the_averaging_loads() -> None:
    from spectramr.data import nex_averaging

    mod = nex_averaging._module
    assert callable(mod.average_reps) and callable(mod.average_split) and callable(mod.group_split)


def test_the_nex_average_takes_the_keywords_the_dataset_passes() -> None:
    import inspect

    from spectramr.data import nex_averaging

    params = inspect.signature(nex_averaging.average_reps).parameters
    assert {"shifts", "exclude_index", "mode", "pair_position", "threads"} <= set(params)


def test_the_twix_header_is_what_the_headers_read() -> None:
    from spectramr.data.readers import headers

    assert "read_twix_header" in headers.HEADER_SYMBOLS
    assert callable(native_extension.spectramr_io.read_twix_header)


def test_the_direct_readers_are_what_the_data_modules_call() -> None:
    from spectramr.data.readers import native

    assert set(native.DIRECT_SYMBOLS) <= set(native.required_symbols())
    assert all(callable(getattr(native_extension.spectramr_io, n)) for n in native.DIRECT_SYMBOLS)


def test_the_poisson_kernels_live_under_masks_and_not_on_the_package_top_level() -> None:
    ext = native_extension.spectramr_io
    assert all(callable(getattr(ext.masks, n)) for n in _POISSON)
    assert not any(hasattr(ext, n) for n in _POISSON), "a top-level alias would hide a wrong call"


def test_the_extension_version_is_the_installed_distribution_version() -> None:
    assert native_extension.extension_version() == version("spectramr-io")


def test_the_quantile_rank_rule_is_handed_to_the_extension_at_import(monkeypatch) -> None:
    from types import SimpleNamespace

    from spectramr.core.quantile import _torch_ranks_in_input_dtype

    seen: list[bool] = []
    fake = SimpleNamespace(set_quantile_rank_rule=seen.append)
    monkeypatch.setitem(__import__("sys").modules, "spectramr_io", fake)
    try:
        importlib.reload(native_extension)
        assert seen == [_torch_ranks_in_input_dtype()]
    finally:
        monkeypatch.undo()
        importlib.reload(native_extension)


_SRC = Path(__file__).resolve().parents[3] / "src" / "spectramr"


def _is_native_handle(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    return (isinstance(f, ast.Name) and f.id == "_native") or (
        isinstance(f, ast.Attribute) and f.attr == "_native"
    )


def _native_calls(source: str) -> list[tuple[str | None, int]]:
    """``(symbol, line)`` of every ``_native().symbol`` / ``getattr(_native(), ...)``; None = computed."""
    found: list[tuple[str | None, int]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and _is_native_handle(node.value):
            found.append((node.attr, node.lineno))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and node.args
            and _is_native_handle(node.args[0])
        ):
            arg = node.args[1] if len(node.args) > 1 else None
            found.append((arg.value if isinstance(arg, ast.Constant) else None, node.lineno))
    return found


def _declared() -> set[str]:
    from spectramr.data.readers import native

    guarded = {
        name
        for module, attr in _GUARDED
        for name in getattr(importlib.import_module(module), attr)
    }
    return guarded | set(native.required_symbols()) | set(_UNGUARDED)


def _undeclared(source: str, rel: str, declared: set[str]) -> list[str]:
    out = []
    for symbol, line in _native_calls(source):
        if symbol is None:
            out.append(f"{rel}:{line}: a computed native symbol")
        elif symbol is not None and symbol not in declared:
            out.append(f"{rel}:{line}: {symbol} is in no guard")
    return out


def test_every_native_call_is_declared() -> None:
    declared = _declared()
    bad = [
        msg
        for path in sorted(_SRC.rglob("*.py"))
        for msg in _undeclared(path.read_text(), path.relative_to(_SRC).as_posix(), declared)
    ]
    assert not bad, "\n".join(bad)


def test_a_planted_undeclared_native_call_is_caught() -> None:
    declared = _declared()
    planted = "def f(p):\n    return native._native().read_unlisted(p)\n"
    assert _undeclared(planted, "x.py", declared) == ["x.py:2: read_unlisted is in no guard"]
    computed = "x = getattr(_native(), name)\n"
    assert _undeclared(computed, "x.py", declared) == ["x.py:1: a computed native symbol"]
    assert _undeclared("h = native._native().hdf5_contains\n", "x.py", declared) == []


def test_the_cortical_surface_table_names_declared_symbols() -> None:
    from spectramr.data.index.cortical_companions import SURFACE_READS
    from spectramr.data.readers import native

    assert {symbol for _, _, symbol in SURFACE_READS} <= set(native.DIRECT_SYMBOLS)


def test_the_twin_config_names_the_sequences_and_anatomies_of_the_library() -> None:
    library = pytest.importorskip("spectramr_io.sequence_library")
    from spectramr_io.patient_twin import list_patients

    from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
    from spectramr.config.schemas.data.scanner_twin_connected_body import BODY
    from spectramr.config.schemas.data.scanner_twin_families import FAMILY_ROWS, UNSERVED
    from spectramr.config.schemas.data.scanner_twin_protocol import _READS
    from spectramr.config.schemas.data.scanner_twin_rodent import RODENTS

    assert {*_READS, *FAMILY_ROWS} == set(library.families()) - set(UNSERVED)
    for family, (needs, reads) in _READS.items():
        # The closed form reads ideal_spoiling, not the sequence.
        assert needs | reads <= {*library.family_options(family), "ideal_spoiling"}, family
    assert set(ANATOMIES) - {*RODENTS, BODY} == {anatomy for anatomy, _, _ in list_patients()}
