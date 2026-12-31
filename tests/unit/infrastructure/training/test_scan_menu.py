"""The scan menu: each row's time and what the limits allow."""

from __future__ import annotations

import pytest
import torch

from spectramr.config.schemas.data.scanner_twin_draw import ScannerDrawSchema
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.training.scan_menu import ScanMenu

from ._scan_harness import agent_block, twin_data

pytest.importorskip("spectramr_io.pulseq")


def _menu(**over: object):
    from spectramr.infrastructure.training.scan_menu import ScanMenu

    return ScanMenu(twin_data(), agent_block(**over), SeedPlan(master=1), torch.device("cpu"))


def test_limits_mask_time_sar_and_scans_before_the_agent() -> None:
    menu = _menu()
    t2w, post = menu.names.index("t2w"), menu.names.index("post")
    assert menu.allowed("nominal", t2w, 0.0, -1.0)
    assert not menu.allowed("nominal", t2w, 119.0, -1.0)
    assert not menu.allowed("nominal", t2w, 0.0, 5.0)
    assert menu.allowed("nominal", post, 0.0, 5.0)
    # The short repetition of the T1-weighted row heats most: a ceiling at the T2w row's masks it.
    ceiling = menu_sar_of_t2w()
    tight = _menu(localiser="t2w", limits={"budget_s": 500, "sar_max": ceiling})
    assert tight.allowed("nominal", t2w, 0.0, -1.0)
    assert not tight.allowed("nominal", tight.names.index("t1w"), 0.0, -1.0)


def menu_sar_of_t2w() -> float:
    from spectramr.infrastructure.training.scan_limits import relative_sar

    rows = agent_block().menu
    return relative_sar(rows["t2w"].scan, 3.0, 3.0) * 1.01


def test_a_localiser_over_the_limits_is_refused() -> None:
    with pytest.raises(ValueError, match="localiser"):
        _menu(limits={"budget_s": 1.0})


def test_an_item_that_is_no_session_is_refused() -> None:
    from spectramr.infrastructure.training.scan_menu import ScanMenu

    with pytest.raises(ValueError, match="session"):
        ScanMenu(
            twin_data().model_copy(update={"item": "scan"}),
            agent_block(),
            SeedPlan(master=1),
            torch.device("cpu"),
        )


def test_values_drawn_per_item_are_refused_by_name() -> None:
    data = twin_data()
    row = data.scanners["nominal"].model_copy(
        update={"draw": ScannerDrawSchema(snr0_factor=(0.5, 2.0))}
    )
    data = data.model_copy(update={"scanners": data.scanners | {"nominal": row}})
    with pytest.raises(ValueError, match=r"scanners\.nominal\.draw"):
        ScanMenu(data, agent_block(), SeedPlan(master=1), torch.device("cpu"))


def test_the_agents_draws_are_keyed_by_role_draw_and_data_rank() -> None:
    from spectramr.infrastructure.training.scan_menu import agent_seed

    plan = SeedPlan(master=1)
    one = agent_seed(plan, "noise", ("train", 0), 0)
    assert one == agent_seed(plan, "noise", ("train", 0), 0)
    others = [
        agent_seed(plan, "lines", ("train", 0), 0),
        agent_seed(plan, "noise", ("train", 0), 1),
        agent_seed(plan, "noise", ("train", 0), 0, rank=1),
    ]
    assert len({one, *others}) == 4


def test_a_written_sequence_serves_the_next_patient() -> None:
    env_menu = ScanMenu(twin_data(), agent_block(), SeedPlan(master=1), torch.device("cpu"))
    scanner, lines = env_menu.scanner, env_menu.lines["nominal", 0]
    key = ("brain", "t1w", 5.0, tuple(lines), 32)
    env_menu.ready("t1w", 5.0, lines)
    first = scanner.sequence("brain", "t1w", 5.0, lines)
    env_menu.ready("t1w", 5.0, lines)
    assert scanner.ahead[key].result() is first
    assert scanner.sequence("brain", "t1w", 5.0, lines) is first and key not in scanner.ahead


def test_a_row_with_fewer_acquired_lines_plays_only_the_central_ones() -> None:
    row = {"scan": {"tr_ms": 500, "te_ms": 15, "acquired_lines": 16}}
    menu = _menu(menu={"t1w": row, "t2w": {"scan": {"tr_ms": 4000, "te_ms": 90}}})
    kept, full = (menu.lines["nominal", menu.names.index(n)] for n in ("t1w", "t2w"))
    assert min(kept) >= 8 and max(kept) < 24
    assert min(full) < 8 or max(full) >= 24


def test_what_an_episode_would_not_read_is_refused() -> None:
    row = {"scan": {"tr_ms": 500, "te_ms": 15, "target_averages": 2}}
    with pytest.raises(ValueError, match="target_averages is not offered"):
        _menu(menu={"t1w": row, "t2w": {"scan": {"tr_ms": 4000, "te_ms": 90}}})
    for shots in ({"family": "radial"}, {"family": "spiral", "interleaves": 16}):
        row = {"scan": {**shots, "tr_ms": 40, "te_ms": 3, "flip_deg": 15}}
        with pytest.raises(ValueError, match=r"\['t1w'\]: an agent plays no radial or spiral"):
            _menu(menu={"t1w": row, "t2w": {"scan": {"tr_ms": 4000, "te_ms": 90}}})
    thin = {"family": "gradient_echo", "tr_ms": 90, "te_ms": 8, "flip_deg": 20, "sequence": {"acceleration": 2}}
    for scan in (thin, {"family": "steam", "tr_ms": 900, "te_ms": 50}):
        with pytest.raises(ValueError, match="its lines times tr_ms"):
            _menu(menu={"t1w": {"scan": scan}, "t2w": {"scan": {"tr_ms": 4000, "te_ms": 90}}})
    data = twin_data()
    low = data.scanners["low"]
    coils = low.coils.model_copy(update={"maps": "espirit"})
    scanners = {**data.scanners, "low": low.model_copy(update={"coils": coils})}
    data = data.model_copy(update={"scanners": scanners})
    with pytest.raises(ValueError, match=r"\['low'\] set coils.maps: espirit"):
        ScanMenu(data, agent_block(), SeedPlan(master=1), torch.device("cpu"))
