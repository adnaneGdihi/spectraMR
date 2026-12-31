"""The scan environment: the mask holds, a seed repeats its episode, the state holds no truth."""

from __future__ import annotations

import pytest
import torch

from spectramr.core.seeding import SeedPlan
from spectramr.data.plane.datasets._scanner_twin_ids import coil_seed_of, patient_seed_of
from spectramr.infrastructure.training.scan_environment import ScanEnvironment

from ._scan_harness import agent_block, twin_data

pytest.importorskip("spectramr_io.pulseq")

PATIENTS = [("train", "brain/healthy", 0), ("train", "brain/tumour", 1)]


def _env(**over: object):
    from spectramr.infrastructure.training.scan_environment import ScanEnvironment

    return ScanEnvironment(
        twin_data(), agent_block(**over), SeedPlan(master=1), torch.device("cpu")
    )


def test_the_mask_is_never_broken_over_ten_thousand_random_steps() -> None:
    env = _env(limits={"budget_s": 120}, scanners=["nominal", "low"], cache_mb=2048)
    gen = torch.Generator().manual_seed(0)
    post = env.menu.names.index("post")
    patients = PATIENTS * 8
    taken = 0
    while taken < 10_000:
        episode = env.reset(patients, [None] * len(patients))
        while not all(episode.done):
            valid = env.valid(episode)
            action = (torch.rand(valid.shape, generator=gen) * valid).argmax(1)
            assert valid.gather(1, action[:, None]).all()
            before = [list(t) for t in episode.takes]
            env.step(episode, action.tolist())
            taken += len(patients)
            for b in range(len(patients)):
                assert episode.used[b] <= 120 + 1e-6
                if before[b][post]:
                    # After the agent only the post-contrast row is taken.
                    assert [a - c for a, c in zip(episode.takes[b], before[b], strict=True)][
                        :post
                    ] == [0] * post
    with pytest.raises(ValueError, match="masked"):
        env.step(episode, [0] * len(patients))


def test_the_same_seed_gives_the_same_episode_and_another_does_not() -> None:
    def play(env) -> dict:
        episode = env.reset(PATIENTS, ["nominal"] * 2)
        env.step(episode, [1, 1])
        return env.observe(episode)

    first, again = play(_env()), play(_env())
    for key in ("observed_contrasts", "contrast_kspace", "acquisition_vector", "scale"):
        torch.testing.assert_close(first[key], again[key], rtol=0, atol=0)
    from spectramr.infrastructure.training.scan_environment import ScanEnvironment

    other = ScanEnvironment(twin_data(), agent_block(), SeedPlan(master=2), torch.device("cpu"))
    assert not torch.equal(play(other)["contrast_kspace"], first["contrast_kspace"])


def test_a_patient_of_the_environment_is_the_patient_and_coils_of_the_datasets() -> None:
    env = _env()
    plan, config = env.menu.plan, env.menu.config
    item = env.menu.scanner.build(
        config.item,
        patient_class="brain/tumour",
        preset="nominal",
        patient_seed=patient_seed_of(plan, "train", "brain/tumour", 1),
        volunteer=None,
        item_seed=3,
        coil_seed=coil_seed_of(plan, config, "nominal"),
    )
    episode = env.reset([PATIENTS[1]], ["nominal"])
    seen = env.observe(episode)
    assert torch.equal(env.truth(episode, seen["scale"])["t1_ms"][0], item["t1_ms"])
    assert torch.equal(seen["sensitivity_complex"][0], item["sensitivity_complex"])


def test_the_observation_holds_no_tissue_truth() -> None:
    env = _env()
    episode = env.reset(PATIENTS, [None] * 2)
    assert not {"t1_ms", "t2_ms", "pd", "adc", "lesion_mask"} & set(env.observe(episode))
    truth = env.truth(episode, env.observe(episode)["scale"])
    assert truth["t1_ms"].shape == (2, 1, 32, 32)


def test_averaging_a_row_keeps_one_slot_and_lowers_its_noise() -> None:
    env = _env()
    episode = env.reset(PATIENTS[:1], ["nominal"])
    once = env.observe(episode)["acquisition_vector"][0, 0, 10]
    env.step(episode, [0])
    twice = env.observe(episode)
    assert episode.takes[0] == [2, 0, 0]
    assert twice["present"].tolist() == [[1.0, 0.0, 0.0]]
    assert float(twice["acquisition_vector"][0, 0, 10]) == pytest.approx(
        float(once) / 2**0.5, rel=0.05
    )


def test_a_menu_has_one_action_per_row_stop_and_scanner_and_no_settings() -> None:
    env = _env(scanners=["nominal", "low"])
    assert (env.actions, env.total, env.stop, env.params) == (6, 6, 3, 0)
    assert env.choices == env.menu.names


@pytest.mark.parametrize(
    "errors",
    [None, {"motion": {"kind": "step", "translation_mm": 8.0, "rotation_deg": 5.0}}],
    ids=["still", "moving"],
)
def test_a_repeat_that_reuses_the_clean_parts_is_the_scan_made_alone(errors) -> None:
    data = twin_data()
    scanner = {"snr0": {"brain": 12.0}, "acceleration": 4.0}
    if errors:
        scanner["errors"] = errors
    data = data.model_validate({**data.model_dump(), "scanners": {"nominal": scanner}})

    def env() -> ScanEnvironment:
        return ScanEnvironment(data, agent_block(), SeedPlan(master=1), torch.device("cpu"))

    kept, patient = env(), PATIENTS[0]
    kept._scan(patient, "nominal", 0, 0)  # fills what a repeat reuses
    second = kept._scan(patient, "nominal", 0, 1)
    alone = env()
    maps, condition = alone._scene(patient, "nominal")
    single = alone.menu.scanner.acquire(
        alone.menu.anatomy, "t1w", maps, condition, alone.menu.lines["nominal", 0],
        alone.menu.seed("noise", (*patient, "nominal", 0, 1), 1),
    )  # fmt: skip
    torch.testing.assert_close(second.measured, single.measured, rtol=0, atol=0)
    assert kept._clean[(*patient, "nominal", "t1w")]


def test_a_patient_lies_where_the_scanner_puts_the_head_and_draws_it_once() -> None:
    from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema

    data = twin_data().model_dump(exclude_unset=True)
    data["scanners"]["nominal"]["head_offset_mm"] = {"y": [14, 14], "x": [0, 0]}
    moved = ScanEnvironment(
        ScannerTwinConfigSchema(**data), agent_block(), SeedPlan(master=1), torch.device("cpu")
    )
    pd, centred = (e._scene(PATIENTS[1], "nominal")[0].pd for e in (moved, _env()))
    cells = round(14 / (224.0 / centred.shape[-2]))
    assert cells and torch.equal(pd, centred.roll(cells, dims=-2))
    assert torch.equal(pd, moved._scene(PATIENTS[1], "nominal")[0].pd)
