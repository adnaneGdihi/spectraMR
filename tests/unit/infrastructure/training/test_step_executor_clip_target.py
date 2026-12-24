"""The step's clip covers every parameter its optimizer steps (audit B4-7, small-fix 2 item 5)."""

import torch

from spectramr.infrastructure.distributed.grad_norm import clip_grad_norm_global_
from spectramr.infrastructure.training.step_executor import StepExecutor


def _pair():
    return torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)


def test_the_model_is_clipped_as_itself_and_the_extra_groups_separately():
    gen_ab, gen_ba = _pair()
    both = torch.optim.SGD([*gen_ab.parameters(), *gen_ba.parameters()], lr=0.1)
    seen = []

    def record(target, epoch, step, model_name):
        seen.append((target, model_name))

    clip = StepExecutor._make_clip_fn(record, gen_ab, 0, 0, "g", both)
    clip(gen_ab)
    assert seen[0] == (gen_ab, "g")  # the model-aware (TP/PP) path sees the model itself
    assert {id(p) for p in seen[1][0].parameters()} == {id(p) for p in gen_ba.parameters()}


def test_an_optimizer_that_steps_only_the_model_clips_only_the_model():
    gen_ab, _ = _pair()
    alone = torch.optim.SGD(gen_ab.parameters(), lr=0.1)
    seen = []
    clip = StepExecutor._make_clip_fn(lambda t, e, s, model_name: seen.append(t), gen_ab, 0, 0, "g", alone)
    clip(gen_ab)
    assert seen == [gen_ab]


def test_the_extra_holder_is_built_once_per_optimizer():
    gen_ab, gen_ba = _pair()
    both = torch.optim.SGD([*gen_ab.parameters(), *gen_ba.parameters()], lr=0.1)
    holders = []
    clip = StepExecutor._make_clip_fn(
        lambda t, e, s, model_name: holders.append(t), gen_ab, 0, 0, "g", both
    )
    clip(gen_ab)
    clip(gen_ab)
    assert holders[1] is holders[3]


def test_every_group_ends_bounded_by_max_norm():
    gen_ab, gen_ba = _pair()
    both = torch.optim.SGD([*gen_ab.parameters(), *gen_ba.parameters()], lr=0.1)
    for p in [*gen_ab.parameters(), *gen_ba.parameters()]:
        p.grad = torch.full_like(p, 100.0)

    def clip_and_log(target, epoch, step, model_name):
        clip_grad_norm_global_(target, 1.0)

    StepExecutor._make_clip_fn(clip_and_log, gen_ab, 0, 0, "g", both)(gen_ab)
    for m in (gen_ab, gen_ba):
        norm = torch.nn.utils.get_total_norm([p.grad for p in m.parameters()])
        assert norm <= 1.0 + 1e-5
