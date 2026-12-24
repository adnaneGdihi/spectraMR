"""Planted cases for the 300-line ceiling's two exemptions (rule 15, 20).

``scan_large_files`` measures ``src/spectramr`` and ``verification/bend``. A ``.bend``
file is exempt when its first line is the generated marker naming a generator that
exists and whose ``TARGET`` literal is that file, or when it is an owner-signed law
file (named exactly as the owner's file under ``verification/bend``). Every other
oversize shape stays an offender.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.bend._generated import marker
from tests.architecture import _fitness_lib

GEN = "scripts/bend/construct_example.py"
PROOF = "verification/bend/construct/example/PROOF.bend"
OTHER = "verification/bend/construct/other/PROOF.bend"
OWNER = "LAWS" + ".bend"
BODY = "import Base\n" + "".join(f"def t{i}() -> U32:\n  {i}\n" for i in range(200))


def _tree(
    tmp_path: Path, rel: str, text: str, generator: str | None = f'TARGET = "{PROOF}"\n'
) -> Path:
    if generator is not None:
        (tmp_path / GEN).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / GEN).write_text(generator)
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _offenders(tmp_path: Path, path: Path) -> set[str]:
    return _fitness_lib.oversized([path], 300, tmp_path)


def test_a_marked_proof_whose_generator_targets_it_is_exempt(tmp_path: Path) -> None:
    path = _tree(tmp_path, PROOF, marker(GEN) + "\n" + BODY)
    assert _offenders(tmp_path, path) == set()


def test_an_owner_law_file_under_the_bend_tree_is_exempt(tmp_path: Path) -> None:
    path = _tree(tmp_path, f"verification/bend/construct/example/{OWNER}", BODY, None)
    assert _offenders(tmp_path, path) == set()


@pytest.mark.parametrize(
    ("rel", "text", "generator"),
    [
        (PROOF, BODY, f'TARGET = "{PROOF}"\n'),
        (PROOF, marker(GEN) + "\n" + BODY, None),
        (PROOF, "import Base\n" + marker(GEN) + "\n" + BODY, f'TARGET = "{PROOF}"\n'),
        (
            PROOF,
            marker(GEN).replace("@generated", "generated") + "\n" + BODY,
            f'TARGET = "{PROOF}"\n',
        ),
        ("src/spectramr/example.py", marker(GEN) + "\n" + "x = 1\n" * 400, f'TARGET = "{PROOF}"\n'),
        ("verification/bend/construct/example/model.bend", BODY, f'TARGET = "{PROOF}"\n'),
        (PROOF, marker(GEN) + "\n" + BODY, f'TARGET = "{OTHER}"\n'),
        (PROOF, marker(GEN) + "\n" + BODY, ""),
        (PROOF, marker(GEN) + "\n" + BODY, f'TARGET = "{PROOF}".lower()\n'),
        (OWNER, BODY, None),
        (f"docs/bend/{OWNER}", BODY, None),
        (f"verification/bend/construct/example/{OWNER.lower()}", BODY, None),
        (f"verification/bend/construct/example/{OWNER}.bak.bend", BODY, None),
    ],
    ids=[
        "unmarked_proof",
        "marker_names_a_missing_generator",
        "marker_not_on_the_first_line",
        "marker_misspelled",
        "marked_python_source",
        "unmarked_model",
        "generator_targets_another_file",
        "generator_without_target",
        "generator_target_not_a_literal",
        "owner_name_at_the_repository_root",
        "owner_name_outside_verification_bend",
        "owner_name_case_variant",
        "owner_name_with_a_suffix",
    ],
)
def test_every_other_oversize_shape_still_fails(
    tmp_path: Path, rel: str, text: str, generator: str | None
) -> None:
    path = _tree(tmp_path, rel, text, generator)
    assert _offenders(tmp_path, path) == {f"{rel} ({text.count(chr(10))} loc)"}


def test_a_short_unmarked_proof_is_not_an_offender(tmp_path: Path) -> None:
    assert _offenders(tmp_path, _tree(tmp_path, PROOF, "import Base\n")) == set()


def test_the_live_scan_measures_bend_files() -> None:
    """The device-contract proof (849 lines, unmarked) is seen, so the Bend scope is wired."""
    current = _fitness_lib.scan_large_files(max_loc=300)
    assert any(
        e.startswith("verification/bend/runtime/device_contract/PROOF.bend") for e in current
    )
