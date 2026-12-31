"""The scan world model: no block sees itself or what comes after it, block by block equals one pass,
and every head gets a gradient. Tensors are made up; nothing is trained."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.scan_blocks import (
    BLOCKS,
    DIRECTIONS,
    block_order,
    instances_of,
    setting_column,
)
from spectramr.infrastructure.training.model_input_contract import resolve_model_in_channels
from spectramr.models.generators.scan_world_model import ScanWorldModel

N, SCANS, COILS = 16, 2, 2


@pytest.fixture
def model() -> ScanWorldModel:
    torch.manual_seed(0)
    net = ScanWorldModel(
        in_channels=SCANS, out_channels=SCANS, num_coils=COILS, image_size=(N, N), patch_size=8,
        width=32, depth=2, heads=4, mixtures=3,
    )  # fmt: skip
    for head in net.heads.values():  # heads start near zero; a leak must show
        torch.nn.init.normal_(head.project.weight, std=0.1)
    return net


def session(model: ScanWorldModel, batch: int = 2, seed: int = 1) -> dict:
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for name, row in BLOCKS.items():
        shape = (batch, SCANS if row.per_scan else 1, model.channels[name])
        shape = (*shape, N, N) if row.kind == "image" else shape
        value = 0.1 + torch.rand(shape, generator=gen)
        if name == "object":
            value = value * torch.tensor([1000.0, 100.0, 1.0, 1e-3])[:, None, None]
        out[name] = (value, torch.ones(shape))
    return out


def test_a_block_is_predicted_from_the_blocks_before_it_only(model):
    blocks = session(model)
    instances = instances_of(list(blocks), SCANS)
    order = block_order("random", instances, torch.Generator().manual_seed(3))
    before = model.predict(blocks, order)
    for position in (0, 4, len(order) - 1):
        name, at = order[position]
        value, known = blocks[name]
        changed = value.clone()
        changed[:, at] *= 3.0
        after = model.predict({**blocks, name: (changed, known)}, order)
        for later, (other, i) in enumerate(order):
            same = torch.equal(before[other]["mean"][:, i], after[other]["mean"][:, i])
            assert same == (later <= position), (name, other, later, position)


def test_block_by_block_equals_one_pass(model):
    blocks = session(model)
    names = ["scan", "clean", "settings", "faults", "object"]
    given = {n: blocks[n] for n in names[:-1]}
    answer = model.generate(given, ["object"])["object"]
    whole = {n: blocks[n] for n in names}
    # generate reads its context in the order of BLOCKS, the object last.
    out = model.predict(whole, [*instances_of(names[:-1], SCANS), ("object", 0)])["object"]
    for key in ("mean", "log_scale"):
        torch.testing.assert_close(answer[key], out[key], atol=1e-5, rtol=1e-4)


def test_generated_blocks_are_read_by_the_next_ones(model):
    blocks = session(model)
    physics = {n: blocks[n] for n in ("object", "field", "coils", "settings")}
    first = model.generate(physics, ["scan", "clean"])
    given = {**physics, "scan": (first["scan"]["value"], torch.ones(2, SCANS, 1, N, N))}
    # A given scan is read before the clean one exactly as a generated one.
    again = model.generate(given, ["clean"])
    assert first["clean"]["value"].shape == (2, SCANS, 1, N, N)
    torch.testing.assert_close(first["clean"]["mean"], again["clean"]["mean"], atol=1e-5, rtol=1e-4)


def test_samples_follow_the_generator_and_differ_from_the_centre(model):
    given = {"scan": session(model)["scan"]}
    draws = [
        model.generate(given, ["settings"], sample=True, generator=torch.Generator().manual_seed(s))
        for s in (0, 0, 1)
    ]
    values = [d["settings"]["value"] for d in draws]
    assert torch.equal(values[0], values[1]) and not torch.equal(values[0], values[2])
    assert values[0].shape == (2, SCANS, BLOCKS["settings"].channels)


def test_an_unknown_value_changes_nothing(model):
    blocks = session(model)
    value, known = blocks["faults"]
    hidden = torch.zeros_like(known)
    order = instances_of(list(blocks), SCANS)
    a = model.predict({**blocks, "faults": (value, hidden)}, order)
    b = model.predict({**blocks, "faults": (value * 9.0, hidden)}, order)
    assert all(torch.equal(a[n]["mean"], b[n]["mean"]) for n in BLOCKS)


def test_scans_alone_give_one_clean_image_each_with_a_gradient(model):
    x = torch.rand(2, SCANS, N, N, requires_grad=True)
    out = model(x)
    assert out.shape == x.shape
    out.square().sum().backward()
    assert x.grad.abs().sum() > 0


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_every_direction_reads_its_stages_in_order(direction):
    instances = instances_of(list(BLOCKS), 3)
    names = block_order(direction, instances)
    assert sorted(names) == sorted(instances)
    if direction == "forward":
        assert names.index(("object", 0)) < names.index(("scan", 0))
    if direction == "backward":
        assert max(names.index(("scan", i)) for i in range(3)) < names.index(("settings", 0))
    if direction == "session":
        assert names.index(("scan", 0)) < names.index(("settings", 1)) < names.index(("scan", 1))


def test_what_cannot_be_read_is_refused(model):
    blocks = session(model)
    with pytest.raises(ValueError, match="permutation"):
        model.predict(blocks, [("scan", 0), ("scan", 0)])
    with pytest.raises(ValueError, match="direction"):
        block_order("sideways", [])
    with pytest.raises(ValueError, match="both given and asked"):
        model.generate(blocks, ["scan"])
    with pytest.raises(ValueError, match="channels"):
        model.generate({"coils": (torch.zeros(1, 1, 3, N, N), torch.ones(1, 1, 3, N, N))}, ["scan"])


def test_several_answers_in_turn_equal_one_pass_over_them(model):
    blocks = session(model)
    first = model.generate({"scan": blocks["scan"]}, ["settings", "faults", "object"])
    held = {n: (first[n]["value"], torch.ones_like(first[n]["value"])) for n in first}
    whole = {"scan": blocks["scan"], **held}
    order = [one for n in ("scan", *first) for one in instances_of([n], SCANS)]
    again = model.predict(whole, order)
    for name in first:
        torch.testing.assert_close(first[name]["mean"], again[name]["mean"], atol=1e-4, rtol=1e-3)


def test_a_scan_without_a_formula_gets_no_signal_prior(model):
    blocks = session(model)
    value, known = (part.clone() for part in blocks["settings"])
    value[:, 0, setting_column("formula")] = 0.0  # say, the scan after contrast agent
    coded = model._coded({**blocks, "settings": (value, known)})
    for at, there in ((0, False), (1, True)):
        signal, held = model._signal(coded["object", 0], coded["settings", at])
        assert bool(held.any()) is there and bool(signal.any()) is there


def test_the_snapshot_check_reads_one_input_channel_per_scan(model):
    assert resolve_model_in_channels(model) == (SCANS, "module.in_channels")


def test_the_next_scan_is_asked_of_the_earlier_ones_and_all_settings(model):
    blocks = session(model)
    given = {n: blocks[n] for n in ("settings", "scan")}
    last = SCANS - 1
    answer = model.generate(given, [("scan", last)])["scan"]["mean"]
    assert answer.shape[1] == 1
    hidden = blocks["scan"][0].clone()
    hidden[:, last] = 7.0
    same = model.generate({**given, "scan": (hidden, blocks["scan"][1])}, [("scan", last)])
    assert torch.equal(answer, same["scan"]["mean"])
    rest = [*instances_of(["settings"], SCANS), *instances_of(["scan"], SCANS)]
    whole = model.predict(given, rest)["scan"]["mean"][:, last:]
    torch.testing.assert_close(answer, whole, atol=1e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="asked for twice"):
        model.generate({"settings": blocks["settings"]}, ["scan", ("scan", 0)])
    with pytest.raises(ValueError, match="not blocks of a session"):
        model.generate({"settings": blocks["settings"]}, [("scan", SCANS)])


def test_a_drawn_fault_strength_is_not_negative(model):
    given = {"scan": session(model)["scan"]}
    drawn = model.generate(given, ["faults"], sample=True, generator=torch.Generator().manual_seed(0))
    assert (drawn["faults"]["value"] >= 0).all() and (drawn["faults"]["value"] > 0).any()
