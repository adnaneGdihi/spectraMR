"""``--adapter-bank`` / ``--adapter-match`` / ``--adapter-override`` of ``spectramr infer``."""

import argparse
from typing import TYPE_CHECKING

from spectramr.config.group_axis import GroupAxis

if TYPE_CHECKING:
    from spectramr.config.schemas.adapter_bank import AdapterBankConfig

__all__ = ["ADAPTER_BANK_FLAGS", "adapter_bank_from_args", "add_adapter_bank_flags"]

_FLAGS = {"adapter_match": "--adapter-match", "adapter_override": "--adapter-override"}
#: The names of all bank flags in the parsed arguments.
ADAPTER_BANK_FLAGS = ("adapter_bank", *_FLAGS)


def add_adapter_bank_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--adapter-bank",
        default=None,
        metavar="DIR",
        help=(
            "Directory of adapter checkpoints, each stamped with the scan group it was trained for "
            "(manifest.lifecycle.adapter_key). Each volume gets the adapter its scan metadata "
            "selects; a scan no adapter matches raises. Needs --adapter-match. No default."
        ),
    )
    parser.add_argument(
        "--adapter-match",
        nargs="+",
        choices=[a.value for a in GroupAxis],
        default=None,
        metavar="AXIS",
        help="The scan axes the adapter is selected on.",
    )
    parser.add_argument(
        "--adapter-override",
        default=None,
        metavar="NAME",
        help="Use this adapter of the bank for every volume, whatever its scan metadata says.",
    )


def adapter_bank_from_args(args: argparse.Namespace) -> "AdapterBankConfig | None":
    """The bank the flags declare, ``None`` when none is; a flag without ``--adapter-bank`` raises."""
    path = getattr(args, "adapter_bank", None)
    if path is None:
        stray = [f for k, f in _FLAGS.items() if getattr(args, k, None)]
        if stray:
            raise ValueError(f"{', '.join(stray)} needs --adapter-bank")
        return None
    match = getattr(args, "adapter_match", None)
    if not match:
        raise ValueError("--adapter-bank needs --adapter-match: the axes an adapter is selected on")
    # Function-local: the schema package costs ~0.3 s and --help must not pay it.
    from spectramr.config.schemas.adapter_bank import AdapterBankConfig

    return AdapterBankConfig(
        path=path, match_on=list(match), override=getattr(args, "adapter_override", None)
    )
