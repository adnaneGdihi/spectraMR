"""Compare a structured output with its characterisation golden.

The storage, the regeneration flag and the missing-file message belong to
``tests.fixtures.golden_io``; this module adds the comparison. Floats compare with ``torch.testing.assert_close`` at fp32 tolerance (the cluster CPU lane
runs another ISA, so bitwise hashes would fail there); ints, bools, strings and key sets
compare exactly.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
import torch

from tests.fixtures.golden_io import GOLDEN_ROOT, REGEN_HINT, load_json, regenerating, write_json

RTOL = 1e-5
ATOL = 1e-6

__all__ = ["assert_same_to_fp32", "check_golden", "golden_mismatch", "mask_bits", "tensor_digest", "to_jsonable"]


#: The recorded value and another instruction set's rounding of it differ by about 1e-6 at most.
FP32_ROUNDING = 5e-6


def assert_same_to_fp32(actual: Any, expected: Any) -> None:
    """Flat reports or single floats: floats to fp32 rounding (relative only), the rest exactly."""
    if isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key, want in expected.items():
            assert type(actual[key]) is type(want), key
            if isinstance(want, float):
                assert actual[key] == pytest.approx(want, rel=FP32_ROUNDING, abs=0.0), key
            else:
                assert actual[key] == want, key
        return
    assert actual == pytest.approx(expected, rel=FP32_ROUNDING, abs=0.0)


def tensor_digest(t: torch.Tensor) -> dict[str, Any]:
    """Shape, dtype and four float64 reductions: enough to catch any change of value or layout."""
    x = t.detach().cpu()
    dtype = str(x.dtype)
    if x.is_complex():
        x = torch.view_as_real(x)
    x = x.to(torch.float64).reshape(-1)
    ramp = torch.linspace(-1.0, 1.0, x.numel(), dtype=torch.float64) if x.numel() else x
    return {
        "shape": list(t.shape),
        "dtype": dtype,
        "sum": float(x.sum()),
        "abs_sum": float(x.abs().sum()),
        "sq_sum": float((x * x).sum()),
        "ramp_sum": float((x * ramp).sum()),
    }


def mask_bits(t: torch.Tensor) -> dict[str, Any]:
    """A binary mask, exactly: its shape and the set positions as one hex string."""
    flat = (t.detach().cpu() != 0).reshape(-1).tolist()
    value = 0
    for bit in flat:
        value = (value << 1) | int(bit)
    return {"shape": list(t.shape), "ones": int(sum(flat)), "hex": format(value, "x")}


def to_jsonable(value: Any) -> Any:
    """Tensors become floats (scalars) or digests; mappings and sequences recurse."""
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().double()) if value.numel() == 1 else tensor_digest(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)  # JSON has no nan/inf; the repr compares exactly
    return value


#: Digest entries that sum signed values and can cancel: their tolerance scales with
#: ``abs_sum``, the size of the terms, so per-element rounding on another ISA stays inside it.
_SIGNED_SUMS = ("sum", "ramp_sum")
#: A parameter step can be near ``ATOL`` itself, where an absolute tolerance passes any value.
_RELATIVE_ONLY = {"max_update": 1e-3}


def _compare(
    expected: Any, actual: Any, where: str, atol: float = ATOL, rtol: float = RTOL
) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{where}: expected a mapping, got {type(actual).__name__}"
        missing, extra = sorted(set(expected) - set(actual)), sorted(set(actual) - set(expected))
        assert not missing and not extra, (
            f"{where}: key set changed; missing={missing} extra={extra}"
        )
        scale = expected.get("abs_sum")
        for key in expected:
            if key in _RELATIVE_ONLY:
                _compare(expected[key], actual[key], f"{where}.{key}", 0.0, _RELATIVE_ONLY[key])
                continue
            tol = RTOL * scale if key in _SIGNED_SUMS and isinstance(scale, float) else ATOL
            _compare(expected[key], actual[key], f"{where}.{key}", max(tol, ATOL))
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), (
            f"{where}: expected a list of {len(expected)}, got {actual!r}"
        )
        for i, (e, a) in enumerate(zip(expected, actual, strict=True)):
            _compare(e, a, f"{where}[{i}]")
    elif isinstance(expected, float):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool), (
            f"{where}: {actual!r}"
        )
        torch.testing.assert_close(
            torch.tensor(float(actual), dtype=torch.float64),
            torch.tensor(expected, dtype=torch.float64),
            rtol=rtol,
            atol=atol,
            msg=lambda m: f"{where}: {m}",
        )
    else:
        assert type(actual) is type(expected) and actual == expected, (
            f"{where}: expected {expected!r}, got {actual!r}"
        )


def _normalised(actual: dict[str, Any]) -> Any:
    return json.loads(json.dumps(to_jsonable(actual)))


def check_golden(relpath: str, actual: dict[str, Any]) -> None:
    """Compare ``actual`` with the stored golden ``tests/fixtures/golden/<relpath>``."""
    if regenerating():
        write_json(GOLDEN_ROOT / relpath, _normalised(actual))
        return
    _compare_stored(relpath, actual)


def _compare_stored(relpath: str, actual: dict[str, Any]) -> None:
    expected = load_json(GOLDEN_ROOT / relpath)
    actual = _normalised(actual)
    try:
        _compare(expected, actual, relpath)
    except AssertionError as err:
        raise AssertionError(f"{err}\n{REGEN_HINT}") from None


def golden_mismatch(relpath: str, actual: dict[str, Any]) -> bool:
    """Whether ``actual`` fails the stored golden: the rule-15 check that a golden can go red.

    Never writes, so a regeneration run cannot store the perturbed value.
    """
    try:
        _compare_stored(relpath, actual)
    except AssertionError:
        return True
    return False
