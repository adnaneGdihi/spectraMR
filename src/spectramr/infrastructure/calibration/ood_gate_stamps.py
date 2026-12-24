"""Predict-time refusals of a gated checkpoint (SPEC-LIFECYCLE-001 U2).

Both run once per predict run, host-side, before the slice loop.
"""

from collections.abc import Mapping

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.calibration.ood_gate import JSONValue


def require_gate(
    section: Mapping[str, JSONValue] | None, checkpoint_path: str, require: bool
) -> None:
    """No gate and ``require`` raises, naming ``spectramr checkpoint-op run`` with ``operation: fit_ood_gate``."""
    if section is None and require:
        raise ConfigurationError(
            f"checkpoint {checkpoint_path} carries no OOD gate; run `spectramr checkpoint-op run` "
            "with `operation: fit_ood_gate` on it first."
        )


def _stamp(section: Mapping[str, JSONValue], key: str) -> JSONValue:
    if key not in section:
        raise ConfigurationError(
            f"the calibration section carries no {key!r} stamp; refit the gate."
        )
    return section[key]


def verify_gate_stamps(
    section: Mapping[str, JSONValue],
    *,
    weights_sha256: str,
    input_sampling: str,
    transform_signature: str,
) -> None:
    """Refuse (``ConfigurationError``) on a changed weights hash, input_sampling or transform signature.

    ``input_sampling='acquired'`` on a gated checkpoint raises first (ruling 6d.4: declared limitation).
    """
    fitted = _stamp(section, "input_sampling")
    if input_sampling == "acquired":
        raise ConfigurationError(
            f"this route reads acquired inputs but the gate was fitted for input_sampling={fitted!r}: "
            "refit the gate on this route (not supported until the acquired-input branch lands, "
            "ruling 6d.4)."
        )
    if (stamped := _stamp(section, "weights_sha256")) != weights_sha256:
        raise ConfigurationError(
            f"weights_sha256 {weights_sha256!r} differs from the gate's {stamped!r}: the weights "
            "changed after the gate was fitted; refit it."
        )
    if fitted != input_sampling:
        raise ConfigurationError(
            f"input_sampling {input_sampling!r} differs from the gate's {fitted!r}: refit the gate "
            "on this route."
        )
    if (stamped := _stamp(section, "transform_signature")) != transform_signature:
        raise ConfigurationError(
            f"transform_signature {transform_signature!r} differs from the gate's {stamped!r}: "
            "refit the gate on this route."
        )
