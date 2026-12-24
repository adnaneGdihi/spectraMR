"""PlaneSpec: canonical bytes, strict decode, stable digest across processes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.data.plane_spec.spec import PlaneSpec, build_plane_spec
from tests.unit.data.plane_spec._settings import make_settings

_ROOT = Path(__file__).resolve().parents[4]
_CHILD = (
    "import sys, json; sys.path.insert(0, '.');"
    "from tests.unit.data.plane_spec._settings import make_settings;"
    "from spectramr.data.plane_spec.spec import build_plane_spec;"
    "from tests.unit.data.plane._twin_codec import doomed;"
    "d = build_plane_spec(make_settings()).digest();"
    "print(json.dumps([d, sorted(m for m in sys.modules if doomed(m))]))"
)


@pytest.fixture(scope="module")
def spec():
    return build_plane_spec(make_settings())


@pytest.fixture
def rust():
    """``from_bytes`` asks Rust's parser whether the bytes are a plane spec."""
    return pytest.importorskip("spectramr_io")


def _body(spec) -> dict:
    return json.loads(spec.to_bytes())


def _with(spec, body: dict) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def test_round_trip_is_equal_and_the_bytes_are_canonical(rust, spec):
    back = PlaneSpec.from_bytes(spec.to_bytes())
    assert back == spec and back.to_bytes() == spec.to_bytes()
    assert (
        spec.to_bytes() == json.dumps(_body(spec), sort_keys=True, separators=(",", ":")).encode()
    )


def test_digest_is_blake2b_hex_and_not_inside_the_bytes(spec):
    assert len(spec.digest()) == 64 and spec.digest().encode() not in spec.to_bytes()
    assert spec.provenance() == {
        "plane_spec_version": 1,
        "plane_spec_digest": spec.digest(),
        "plane_rules": dict(spec.rules),
    }


def test_two_builds_of_one_config_are_byte_identical(spec):
    assert build_plane_spec(make_settings()).to_bytes() == spec.to_bytes()


def test_planted_unknown_top_level_key_raises_by_name(rust, spec):
    body = {**_body(spec), "extra_section": 1}
    with pytest.raises(PlaneRefused, match="extra_section"):
        PlaneSpec.from_bytes(_with(spec, body))


def test_planted_missing_section_raises_by_name(rust, spec):
    body = _body(spec)
    del body["loader"]
    with pytest.raises(PlaneRefused, match="loader"):
        PlaneSpec.from_bytes(_with(spec, body))


@pytest.mark.parametrize("version", [2, 0, "1"])
def test_planted_unknown_version_raises(rust, spec, version):
    with pytest.raises(PlaneRefused, match="version"):
        PlaneSpec.from_bytes(_with(spec, {**_body(spec), "plane_spec": version}))


@pytest.mark.parametrize("text", [b"NaN", b"[1,", b"\xff", b'{"plane_spec": 1}'])
def test_bytes_that_are_not_canonical_json_are_refused_by_rust(rust, text):
    with pytest.raises(PlaneRefused) as err:
        PlaneSpec.from_bytes(text)
    assert (err.value.area, err.value.kind) == ("spec", "canonical")


def test_the_digest_is_stable_across_processes_and_hash_seeds(spec):
    def run(seed: str):
        # The child inherits the parent's CUDA visibility: the loader plan stamps pin_memory from it.
        paths = [str(_ROOT / "src"), os.environ.get("PYTHONPATH", "")]
        env = {
            **os.environ,
            "PYTHONHASHSEED": seed,
            "PYTHONPATH": os.pathsep.join(p for p in paths if p),
        }
        out = subprocess.run(
            ["nice", "-n", "19", sys.executable, "-W", "ignore", "-c", _CHILD],
            cwd=_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(out.stdout.strip().splitlines()[-1])

    (d1, doomed1), (d2, doomed2) = run("1"), run("987")
    assert d1 == d2 == spec.digest()
    assert doomed1 == doomed2


def test_the_fallback_walk_digests_like_the_director_passed_steps(spec):
    from spectramr.data.chain.chain_plan import walk_chain
    from spectramr.data.plane_spec import build

    settings = make_settings()
    config = build.checked_chain_config(
        settings, build.loader_patch(build.patches_section(settings, None, ()))
    )
    steps = {r: tuple(walk_chain(config, r)) for r in set(build.CHAIN_ROLE_OF.values())}
    assert build_plane_spec(settings, chain_steps=steps).digest() == spec.digest()
