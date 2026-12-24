"""``docs/known_limitations.rst`` states schema facts; pin them to the live schema.

This page ships. Its numbers are the ones a reader trusts instead of measuring, so
a stale figure here is worse than no figure -- and the page cannot be checked by
re-running the command it publishes, because that command was itself the source of
the error it would be confirming: it unwrapped a fixed number of ``typing.get_args``
levels and therefore could not see a discriminated union's members, which is where
three of the eight ``extra="allow"`` classes live.

So these tests compare the page against a **fixed-point** walk of the live schema
rather than against a frozen constant. When the schema drifts the failure names the
number to update, instead of the page quietly going stale.
"""

from __future__ import annotations

import re
import typing
from pathlib import Path

import pytest
from pydantic import BaseModel

from spectramr.config.settings import TrainingSettings

DOC = Path(__file__).resolve().parents[3] / "docs" / "known_limitations.rst"


def _models_in(annotation: object) -> set[type[BaseModel]]:
    """Every ``BaseModel`` in an annotation, unwrapping ``get_args`` to a fixed point.

    A fixed depth is not enough: a discriminated union is annotated
    ``Optional[Annotated[A | B | ..., FieldInfo(discriminator=...)]]``, so its members
    first appear three levels down.
    """
    found: set[type[BaseModel]] = set()
    stack = [annotation]
    while stack:
        item = stack.pop()
        if isinstance(item, type) and issubclass(item, BaseModel):
            found.add(item)
        stack.extend(typing.get_args(item))
    return found


def _walk() -> set[type[BaseModel]]:
    seen: set[type[BaseModel]] = set()

    def visit(model: type[BaseModel]) -> None:
        if model in seen:
            return
        seen.add(model)
        for field in model.model_fields.values():
            for sub in _models_in(field.annotation):
                visit(sub)

    visit(TrainingSettings)
    return seen


@pytest.fixture(scope="module")
def reachable() -> set[type[BaseModel]]:
    return _walk()


@pytest.fixture(scope="module")
def doc_text() -> str:
    return DOC.read_text(encoding="utf-8")


def _policy(model: type[BaseModel]) -> str:
    return model.model_config.get("extra") or "ignore"


def test_the_allow_class_list_is_the_live_set(reachable, doc_text):
    """The bulleted list of open schemas must be exactly the live ``allow`` set.

    An omission is the harmful direction: the page tells the reader which blocks
    silently carry a misspelled key, so a class missing from it is a class the
    reader has been told is safe.
    """
    section = doc_text.split('are ``extra="allow"``:', 1)[1].split(".. [#du]", 1)[0]
    documented = sorted(re.findall(r"\* ``(\w+)``", section))
    live = sorted(m.__name__ for m in reachable if _policy(m) == "allow")
    assert documented == live


def test_the_class_counts_match_the_live_schema(reachable, doc_text):
    total = len(reachable)
    forbid = sum(1 for m in reachable if _policy(m) == "forbid")
    ignore = sum(1 for m in reachable if _policy(m) == "ignore")

    # The noun is prose ("model"/"schema" classes) and has already been reworded
    # once; the count and the sentence frame are what this test is about, so the
    # regex must not break on a wording change. A miss says so explicitly rather
    # than surfacing as AttributeError on None.
    m = re.search(r"of the (\d+) \w+ classes reachable", doc_text)
    assert m, "the doc no longer states a reachable-class total in the expected frame"
    stated_total = int(m.group(1))
    stated_forbid = int(re.search(r"\*\*(\d+) are\*\* ``extra=\"forbid\"``", doc_text).group(1))
    stated_ignore = int(re.search(r"\*\*(\d+) are\*\* ``extra=\"ignore\"``", doc_text).group(1))

    assert (stated_total, stated_forbid, stated_ignore) == (total, forbid, ignore)


_COUNT_WORDS = {
    5: "Five",
    6: "Six",
    7: "Seven",
    8: "Eight",
    9: "Nine",
    10: "Ten",
    11: "Eleven",
    12: "Twelve",
    20: "Twenty",
    21: "Twenty-one",
    22: "Twenty-two",
}

# ``[\w-]``, not ``\w``: the table above spells 21 and 22 with a hyphen, which
# ``\w`` does not match -- see the pairing test at the foot of this module.
_HEADING_RE = r"^([\w-]+) schema classes accept \*any\* key$"


def test_the_heading_count_word_matches_the_list_length(doc_text):
    """The heading says a number in words; a list edit must not leave it behind."""
    section = doc_text.split('are ``extra="allow"``:', 1)[1].split(".. [#du]", 1)[0]
    n = len(re.findall(r"\* ``(\w+)``", section))
    m = re.search(_HEADING_RE, doc_text, re.M)
    assert m, "the doc no longer states the open-class count as a word in its heading"
    assert m.group(1) == _COUNT_WORDS[n]


def test_every_spelling_in_the_table_is_matchable_by_the_heading_regex():
    r"""The blindness this pair had: a table entry the regex cannot match.

    ``_HEADING_RE`` was ``^(\w+) schema classes ...`` while the table already
    offered ``Twenty-one`` and ``Twenty-two`` -- and ``\w`` excludes ``-``. So the
    day the live count reached 21 the test above began failing with
    ``AttributeError`` on *any* page content, correct spelling included, and the
    page could not be made green without editing this file. The regex had only
    ever been exercised on the un-hyphenated half of its own vocabulary.
    """
    for n, word in _COUNT_WORDS.items():
        probe = f"{word} schema classes accept *any* key"
        m = re.search(_HEADING_RE, probe, re.M)
        assert m and m.group(1) == word, f"{word!r} (n={n}) is unmatchable by _HEADING_RE"


def test_the_published_walk_reaches_a_discriminated_union_member(reachable):
    """The regression this page's own re-measure command used to have.

    ``ColdParams`` is reachable only through the discriminated union at
    ``TrainingStrategyConfigSchema.diffusion``. Any walk that cannot see it will
    under-report the open-schema list, which is how the page came to say five.
    """
    assert "ColdParams" in {m.__name__ for m in reachable}
