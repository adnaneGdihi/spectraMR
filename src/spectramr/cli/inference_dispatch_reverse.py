"""The reverse-loop flags shared by every inference verb, split from :mod:`spectramr.cli.inference_dispatch`."""

from __future__ import annotations

import argparse

#: ``kspace_process.VALID_REVERSE_MODES`` and ``reverse_physics.VALID_OBSERVED_INPUT``, spelt
#: here so the parser does not load the model packages; a unit test pins them equal.
REVERSE_MODE_CHOICES: tuple[str, ...] = (
    "additive",
    "additive_normalized",
    "replace_freeze",
    "replace_freeze_dc",
    "replace_freeze_dc_t0",
    "reveal_refine_dc",
    "single_call_dc",
    "support_ordered_dc",
)
REVERSE_OBSERVED_INPUT_CHOICES: tuple[str, ...] = ("measurement", "state")


def add_reverse_override_flags(parser: argparse.ArgumentParser, scope: str) -> None:
    """``--reverse-mode`` and ``--reverse-observed-input``, the same flags on every inference verb."""
    parser.add_argument(
        "--reverse-mode",
        choices=REVERSE_MODE_CHOICES,
        default=None,
        help=(
            f"Sample {scope} with this reverse loop; sets "
            "model.model_kwargs.reverse_sampling_mode. Checked against the arm's other "
            "reverse keys and dc_method before any model loads; a campaign or --test-split "
            "pass writes to inference/reverse_<mode>[_<obs>]/. No default."
        ),
    )
    parser.add_argument(
        "--reverse-observed-input",
        choices=REVERSE_OBSERVED_INPUT_CHOICES,
        default=None,
        help=(
            "What the denoiser reads on the observed bins under the overridden loop; sets "
            "model.model_kwargs.reverse_observed_input. Needs --reverse-mode. No default."
        ),
    )


def add_reverse_read_flags(parser: argparse.ArgumentParser) -> None:
    """``--reverse-mode`` and ``--reverse-observed-input`` on a verb that reads a keyed pass."""
    parser.add_argument(
        "--reverse-mode",
        choices=REVERSE_MODE_CHOICES,
        default=None,
        help=(
            "Read every arm's inference/reverse_<mode>[_<obs>]/ pass (written by `campaign infer "
            "--reverse-mode`) instead of its training run's rows; an arm without it is refused."
        ),
    )
    parser.add_argument(
        "--reverse-observed-input",
        choices=REVERSE_OBSERVED_INPUT_CHOICES,
        default=None,
        help="The <obs> suffix of the pass to read. Needs --reverse-mode.",
    )


__all__ = [
    "REVERSE_MODE_CHOICES",
    "REVERSE_OBSERVED_INPUT_CHOICES",
    "add_reverse_override_flags",
    "add_reverse_read_flags",
]
