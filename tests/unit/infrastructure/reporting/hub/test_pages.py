"""Every hub page carries its depth, so links resolve from any folder."""

from __future__ import annotations

import json
import re
from pathlib import Path

from spectramr.infrastructure.reporting.hub.pages import BLOCKS, CAMPAIGN, HOME, RUN, write_page


def _xpage(page: Path) -> dict:
    return json.loads(re.search(r"window\.XPAGE=(\{.*?\});", page.read_text()).group(1))


def test_every_listed_block_exists() -> None:
    assert set(HOME) | set(CAMPAIGN) | set(RUN) <= BLOCKS.keys()


def test_depth_prefixes_assets_and_data(tmp_path: Path) -> None:
    page = write_page(tmp_path, "run/x.html", title="x", blocks=RUN, xpage={"kind": "run"})
    html = page.read_text()
    assert _xpage(page)["root"] == "../"
    assert "src='../_hub_data/index.js'" in html
    assert "src='../_assets/hub_core.js'" in html
    assert "id='x-filters'" in html
    home = write_page(tmp_path, "index.html", title="h", blocks=HOME, xpage={"kind": "home"})
    assert _xpage(home)["root"] == ""


def test_filter_bar_follows_the_campaign_description(tmp_path: Path) -> None:
    html = write_page(
        tmp_path, "campaign/c.html", title="c", blocks=CAMPAIGN, xpage={"kind": "campaign"}
    ).read_text()
    assert html.index("id='x-cp-purpose'") < html.index("id='x-filters'")


def test_titles_override(tmp_path: Path) -> None:
    html = write_page(
        tmp_path,
        "campaign/c.html",
        title="c",
        blocks=("overview",),
        xpage={},
        titles={"overview": "Runs at a glance"},
    ).read_text()
    assert "Runs at a glance" in html


def test_payload_cannot_close_the_script(tmp_path: Path) -> None:
    page = write_page(tmp_path, "p.html", title="p", blocks=("overview",), xpage={"n": "</script>"})
    assert '</script>"' not in page.read_text()
