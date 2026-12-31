"""``--adapt-*`` of ``spectramr infer`` and ``serve``."""

import argparse
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spectramr.config.schemas.inference_adaptation import InferenceAdaptationConfig

__all__ = ["ADAPTATION_FLAGS", "adaptation_from_args", "add_adaptation_flags"]

_NEEDED = {"adapt_steps": "--adapt-steps", "adapt_lr": "--adapt-lr"}
_FLAGS = {"adapt_objective": "--adapt-objective", **_NEEDED, "adapt_params": "--adapt-params"}
#: Their names in the parsed arguments.
ADAPTATION_FLAGS = tuple(_FLAGS)


def add_adaptation_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--adapt-objective",
        choices=["kspace_consistency", "ssdu_holdout", "replay"],
        default=None,
        help="Adapt the weights to each input before predicting it, on its own measured k-space; the "
        "checkpoint's weights are restored after it. Needs --adapt-steps and --adapt-lr. "
        "replay is for session files. Off by default.",
    )
    parser.add_argument("--adapt-steps", type=int, default=None, help="Gradient steps per input")
    parser.add_argument("--adapt-lr", type=float, default=None, help="Their learning rate")
    parser.add_argument(
        "--adapt-params",
        nargs="+",
        default=None,
        metavar="TEXT",
        help="Adapt only the parameters whose name contains one of these (default: all)",
    )


def adaptation_from_args(args: argparse.Namespace) -> "InferenceAdaptationConfig | None":
    """The adaptation the flags declare, None without them; an incomplete set raises."""
    given = {name: getattr(args, name, None) for name in _FLAGS}
    if given["adapt_objective"] is None:
        if stray := [_FLAGS[k] for k, v in given.items() if v is not None]:
            raise SystemExit(f"{', '.join(stray)} needs --adapt-objective")
        return None
    if absent := [flag for name, flag in _NEEDED.items() if given[name] is None]:
        raise SystemExit(f"--adapt-objective needs {', '.join(absent)}")
    # Function-local: the schema package costs ~0.3 s and --help must not pay it.
    from spectramr.config.schemas.inference_adaptation import InferenceAdaptationConfig

    return InferenceAdaptationConfig(
        objective=given["adapt_objective"],
        steps=given["adapt_steps"],
        learning_rate=given["adapt_lr"],
        parameters=given["adapt_params"],
    )
