"""The ``torch.distributed.run`` prefix of a single-node process-group launch."""

from __future__ import annotations

__all__ = ["DISTRIBUTED_TRAIN_VERB", "process_group_args"]

#: The only verb that calls ``setup_distributed``; ``train`` never creates the group.
DISTRIBUTED_TRAIN_VERB = "train-distributed"


def process_group_args(nproc_per_node: int | str, master_port: int | str) -> list[str]:
    """Interpreter arguments that start ``nproc_per_node`` ranks of ``spectramr.cli`` on this node.

    The rendezvous is static on loopback: ``--standalone`` resolves the host's own name, and hangs
    until the store times out where that name does not resolve.

    Args:
        nproc_per_node: Rank count, or torchrun's ``"gpu"`` (one rank per visible GPU).
        master_port: A port, or the shell expression that computes one on the node.
    """
    return [
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        f"--nproc_per_node={nproc_per_node}",
        "--master_addr=127.0.0.1",
        f"--master_port={master_port}",
        "-m",
        "spectramr.cli",
    ]
