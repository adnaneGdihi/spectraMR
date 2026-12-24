"""Planted model mutations for wire/rank_device: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "wire/rank_device"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "host_binds_node_cuda": (
        "host_rank_binds_no_accelerator",
        "when(accel, indexed(k, single, local), OnHost{})",
        "when(accel, indexed(k, single, local), when(node_cuda, OnIndex{Cuda{}, local}, OnHost{}))",
    ),
    "rank_type_is_cuda": (
        "rank_device_follows_run_device",
        "    case False{}:\n      OnIndex{k, n}",
        "    case False{}:\n      OnIndex{Cuda{}, n}",
    ),
    "every_rank_on_device_0": (
        "rank_device_follows_run_device",
        "    case False{}:\n      OnIndex{k, n}",
        "    case False{}:\n      OnIndex{k, 0n}",
    ),
    "single_device_refuses_rank_0": (
        "single_device_rank_zero_binds_it",
        "        case 0n:\n          OnIndex{k, 0n}",
        "        case 0n:\n          Refused{}",
    ),
    "single_device_shared": (
        "single_device_other_rank_refuses",
        "        case 1n+p:\n          Refused{}",
        "        case 1n+p:\n          OnIndex{k, 0n}",
    ),
    "single_device_on_host": (
        "model_is_spec",
        "        case 1n+p:\n          Refused{}",
        "        case 1n+p:\n          OnHost{}",
    ),
}
