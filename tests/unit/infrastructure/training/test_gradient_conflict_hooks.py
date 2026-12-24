"""Which parameter hooks the recorder's ``autograd.grad(inputs=params)`` fires.

The DDP reducer and DeepSpeed ZeRO-1/2 reduce gradients from hooks on each parameter's
``AccumulateGrad`` node (a node post-hook, or ``register_post_accumulate_grad_hook``).
``autograd.grad`` with leaf ``inputs`` captures the gradient at the edge and never runs
that node, so neither fires; a tensor hook (``Tensor.register_hook``) does fire, which is
why ``gradient_conflict._backward_hooks`` refuses one.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.unit


def _counted_linear() -> tuple[torch.nn.Linear, dict[str, int], list]:
    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 3)
    fired = {"node_post": 0, "post_accumulate": 0, "tensor": 0}
    nodes = []  # held, as the reducer holds them: a dropped node is rebuilt without the hook

    def bump(key: str):
        def hook(*_):
            fired[key] += 1

        return hook

    for p in lin.parameters():
        acc = p.expand_as(p).grad_fn.next_functions[0][0]  # the AccumulateGrad node
        nodes.append(acc)
        acc.register_hook(bump("node_post"))  # the DDP reducer's mechanism
        p.register_post_accumulate_grad_hook(bump("post_accumulate"))  # newer DeepSpeed ZeRO
        p.register_hook(bump("tensor"))
    return lin, fired, nodes


def test_autograd_grad_skips_the_accumulate_grad_hooks() -> None:
    lin, fired, _nodes = _counted_linear()
    loss = lin(torch.randn(5, 4)).pow(2).mean()
    torch.autograd.grad(loss, list(lin.parameters()), retain_graph=True, allow_unused=True)
    torch.autograd.grad(2 * loss, list(lin.parameters()), retain_graph=True, allow_unused=True)
    assert fired == {"node_post": 0, "post_accumulate": 0, "tensor": 4}
    assert all(p.grad is None for p in lin.parameters())

    loss.backward()  # the real backward still fires each hook once per parameter
    assert fired == {"node_post": 2, "post_accumulate": 2, "tensor": 6}
