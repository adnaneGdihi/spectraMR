"""The TWIX decode and header parse are spectramr_io's; no Python decoder lives in src."""

from __future__ import annotations

import ast

import pytest

from ._fitness_lib import SRC_ROOT, forbidden_shapes, iter_src_files, parse_file

_DEFS = {
    "parse_twix_header", "detect_twix_version", "parse_ascconv", "TwixHeader",
    "TwixMeasurement", "_read_vd_acquisitions", "_read_measurement_table",
    "_read_protocol_text", "_header_from_protocol",
}  # fmt: skip
_TOKENS = ("ASCCONV", "iMaxNoOfRxChannels", "sLoopCounter", "ushUsedChannels")


def twix_decoder_violations(source: str | ast.Module, package: str | None = None) -> list[str]:
    """Each shape a second TWIX decoder takes: an import of the retired module, a definition of
    its entry points, or a string literal naming the protocol block or scan-header fields."""
    return forbidden_shapes(
        source,
        modules={"spectramr.data.twix"},
        def_names=_DEFS,
        string_tokens=_TOKENS,
        package=package,
    )


def test_no_module_of_src_decodes_twix() -> None:
    bad = {}
    for p in iter_src_files():
        package = ".".join(p.relative_to(SRC_ROOT.parent).parts[:-1])
        if v := twix_decoder_violations(parse_file(p), package):
            bad[str(p.relative_to(SRC_ROOT))] = v
    assert bad == {}


def test_the_python_decoder_file_is_gone() -> None:
    assert not (SRC_ROOT / "data" / "twix.py").exists()


@pytest.mark.parametrize(
    "planted",
    [
        "from spectramr.data.twix import read_twix\n",
        "from spectramr.data import twix\n",
        "from spectramr.data import twix as t\n",
        "import spectramr.data.twix\n",
        "import spectramr.data.twix as t\n",
        "def parse_twix_header(path):\n    return {}\n",
        "async def parse_twix_header(path):\n    return {}\n",
        "def detect_twix_version(fh):\n    return 'vd', 1\n",
        "class TwixHeader:\n    pass\n",
        "def _read_vd_acquisitions(fh, at):\n    return None\n",
        "BEGIN = '### ASCCONV BEGIN'\n",
        "TOKEN = 'iMaxNoOfRxChannels'\n",
        "FIELD = 'sLoopCounter.Lin'\n",
    ],
)
def test_a_planted_decoder_turns_the_detector_red(planted: str) -> None:
    assert twix_decoder_violations(planted)


@pytest.mark.parametrize("planted", ["from .twix import read_twix\n", "from . import twix\n"])
def test_a_relative_import_of_the_decoder_turns_the_detector_red(planted: str) -> None:
    assert twix_decoder_violations(planted, "spectramr.data")
