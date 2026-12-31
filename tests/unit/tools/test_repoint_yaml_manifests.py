"""``tools/manifest/repoint_yaml_manifests.py``: each retired manifest shape, planted, gets its verdict."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

TOOL = Path(__file__).resolve().parents[3] / "tools" / "manifest" / "repoint_yaml_manifests.py"


def _tool():
    spec = importlib.util.spec_from_file_location("repoint_yaml_manifests", TOOL)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # a dataclass resolves its annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


rp = _tool()

ARM = """config_version: '1.0'
workflow:
  regime: supervised
data:
  dataset_type: kspace
  split:
    type: {split}  # the partition owner
    validation_fraction: 0.1
  source:
    root: databases/m4raw/data
{source}training:
  epochs: 1
"""


def _arm(source: str, split: str = "auto", version: str = "'1.0'") -> str:
    return ARM.format(source=source, split=split).replace("'1.0'", version, 1)


@pytest.fixture
def manifests(tmp_path: Path) -> Path:
    d = tmp_path / "manifests"
    d.mkdir()
    (d / "present.json").write_text("{}")
    return d


def _rw(text: str, manifests: Path):
    return rp.rewrite(text, Path("arm.yaml"), manifests)


M4RAW_PAIR = (
    "    index_path: data/manifests/m4raw_train.json  # NEX train\n"
    '    validation_index_path: "data/manifests/m4raw_multicoil_val.json"\n'
)


def test_a_train_and_val_pair_folds_into_the_hint_partition_and_keeps_comments(manifests):
    res = _rw(_arm(M4RAW_PAIR), manifests)
    assert res.verdict == "ok", res.reasons
    assert "    index_path: data/manifests/m4raw_data_slicechunked.json  # NEX train\n" in res.text
    assert "validation_index_path" not in res.text
    assert "    type: manifest  # the partition owner\n" in res.text
    # Every other line is byte-identical: the edit is line-targeted, never a re-dump.
    before = [x for x in _arm(M4RAW_PAIR).split("\n") if "index_path" not in x and "type:" not in x]
    after = [x for x in res.text.split("\n") if "index_path" not in x and "type:" not in x]
    assert before == after


def test_a_partition_another_split_type_owns_is_not_replaced(manifests):
    res = _rw(_arm(M4RAW_PAIR, split="random"), manifests)
    assert res.verdict == "failed"
    assert "data.split.type='random' owns the partition" in res.reasons[0]


def test_a_lone_m4raw_training_manifest_also_takes_the_hint_partition(manifests):
    res = _rw(_arm("    index_path: data/manifests/m4raw_multicoil_train.json\n"), manifests)
    assert res.verdict == "ok"
    assert "type: manifest" in res.text


def test_a_test_manifest_on_its_training_file_becomes_the_hint_test_side(manifests):
    src = M4RAW_PAIR + "    test_index_path: data/manifests/m4raw_multicoil_test.json\n"
    res = _rw(_arm(src), manifests)
    assert res.verdict == "ok", res.reasons
    assert "index_path" not in res.text.replace("    index_path: data/manifests/m4raw_data", "")
    assert "    type: manifest  # the partition owner\n" in res.text
    assert "\ndata:\n  enable_test_split: true\n" in res.text


def test_an_enable_test_split_line_is_set_rather_than_duplicated(manifests):
    src = M4RAW_PAIR + "    test_index_path: data/manifests/m4raw_multicoil_test.json\n"
    text = _arm(src).replace("training:", "  enable_test_split: false  # kept comment\ntraining:")
    res = _rw(text, manifests)
    assert res.text.count("enable_test_split") == 1
    assert "  enable_test_split: true  # kept comment" in res.text


def test_a_test_manifest_that_is_not_the_test_side_is_listed(manifests):
    src = M4RAW_PAIR + "    test_index_path: data/manifests/m4raw_multicoil_val.json\n"
    res = _rw(_arm(src), manifests)
    assert res.verdict == "listed" and res.text is None
    assert "not that file's 'test' side" in res.reasons[0]


def test_a_validation_manifest_of_another_dataset_beside_m4raw_is_listed(manifests):
    src = (
        "    index_path: data/manifests/m4raw_train.json\n"
        "    validation_index_path: data/manifests/present.json\n"
    )
    assert _rw(_arm(src), manifests).verdict == "listed"


@pytest.mark.parametrize(
    ("stem", "verdict", "reason"),
    [
        ("mrixfields2026_train", "refused", "refused by name"),
        ("m4raw_train_nex3", "listed", "no v1 equivalent is known"),
        ("m4raw_multicoil_val_image_reconstructed", "listed", "derived tree"),
        ("cambridge_federated", "listed", "no v1 equivalent is known"),
    ],
)
def test_names_with_no_v1_equivalent_are_listed_not_guessed(manifests, stem, verdict, reason):
    res = _rw(_arm(f"    paired_manifest_path: data/manifests/{stem}.json\n"), manifests)
    assert res.verdict == verdict and res.text is None
    assert reason in res.reasons[0]


@pytest.mark.parametrize(
    ("stem", "target", "side"),
    [
        ("ulf_paired_v7", "ulf_paired_64mt_3t", rp.SEEDED),
        ("fastmri_brain_multicoil_train_split_train", "brain_fastmri", rp.SEEDED),
        ("fastmri_knee_singlecoil_split_val", "knee_fastmri", rp.SEEDED),
        ("fastmri_brain_train", "brain_fastmri", "train"),
        ("fastmri_knee_singlecoil", "knee_fastmri", "train"),
        ("fastmri_knee_singlecoil_val", "knee_fastmri", "val"),
        ("m4raw_multicoil_test", "m4raw_data_slicechunked", "test"),
        ("m4raw_train_slicechunked", "m4raw_data_slicechunked", "train"),
        ("m4raw_multicoil_val_slicechunked", "m4raw_data_slicechunked", "val"),
        ("m4raw_multicoil_test_slicechunked", "m4raw_data_slicechunked", "test"),
        ("m4raw_train_nex3_slicechunked", "m4raw_data_slicechunked_nex3", "train"),
        ("m4raw_multicoil_train_nex2_slicechunked", "m4raw_data_slicechunked_nex2", "train"),
        ("m4raw_multicoil_val_nex3_slicechunked", "m4raw_data_slicechunked_nex3", "val"),
        ("m4raw_multicoil_test_nex3_slicechunked", "m4raw_data_slicechunked_nex3", "test"),
    ],
)
def test_the_table_maps_by_name_and_takes_the_anatomy_the_name_carries(stem, target, side):
    assert rp.map_name(stem) == (target, side)


NEX3 = (
    "    index_path: data/manifests/m4raw_train_nex3_slicechunked.json\n"
    "    validation_index_path: data/manifests/m4raw_multicoil_val_nex3_slicechunked.json\n"
    "    test_index_path: data/manifests/m4raw_multicoil_test_nex3_slicechunked.json\n"
)


def test_the_nex_sides_fold_into_the_hint_partition_of_the_nex_file(manifests):
    res = _rw(_arm(NEX3), manifests)
    assert res.verdict == "ok", res.reasons
    assert "    index_path: data/manifests/m4raw_data_slicechunked_nex3.json\n" in res.text
    assert "validation_index_path" not in res.text and "test_index_path" not in res.text
    assert "    type: manifest  # the partition owner\n" in res.text
    assert "  enable_test_split: true\n" in res.text


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("m4raw_multicoil_val_nex3_slicechunked", "m4raw_multicoil_val_nex2_slicechunked"),
        ("m4raw_multicoil_val_nex3_slicechunked", "m4raw_multicoil_val"),
    ],
)
def test_a_nex_side_on_another_file_is_listed(manifests, old, new):
    res = _rw(_arm(NEX3.replace(old, new)), manifests)
    assert res.verdict == "listed" and res.text is None
    assert "validation_index_path is declared beside a training manifest" in res.reasons[0]


ULF = "    paired_manifest_path: 'data/manifests/ulf_paired_v7.json'\n"


@pytest.mark.parametrize("split", ["auto", "manifest"])
def test_a_ulf_arm_without_a_config_owned_split_takes_the_seeded_random_split(manifests, split):
    res = _rw(_arm(ULF, split=split), manifests)
    assert res.verdict == "ok", res.reasons
    assert "    paired_manifest_path: 'data/manifests/ulf_paired_64mt_3t.json'\n" in res.text
    assert "    type: random  # the partition owner\n" in res.text
    assert "    validation_fraction: 0.1\n" in res.text


@pytest.mark.parametrize("split", ["random", "loso_subject", "subjects"])
def test_a_ulf_arm_whose_config_owns_the_split_keeps_it(manifests, split):
    res = _rw(_arm(ULF, split=split), manifests)
    assert res.verdict == "ok"
    assert f"    type: {split}  # the partition owner\n" in res.text


def test_a_ulf_arm_with_no_split_block_gets_one(manifests):
    text = _arm(ULF).replace("  split:\n    type: auto  # the partition owner\n", "")
    text = text.replace("    validation_fraction: 0.1\n", "")
    res = _rw(text, manifests)
    assert res.verdict == "ok"
    assert "\ndata:\n  split:\n    type: random\n  dataset_type: kspace\n" in res.text


def test_a_seeded_split_under_a_site_holdout_is_not_replaced(manifests):
    res = _rw(_arm(ULF, split="loso"), manifests)
    assert res.verdict == "failed"
    assert "data.split.type='loso' owns the partition" in res.reasons[0]


FASTMRI_HALVES = (
    "    index_path: data/manifests/fastmri_brain_multicoil_train_split_train.json\n"
    "    validation_index_path: data/manifests/fastmri_brain_multicoil_train_split_val.json\n"
)


def test_the_seeded_fastmri_halves_become_the_seeded_split_of_one_file(manifests):
    res = _rw(_arm(FASTMRI_HALVES, split="manifest"), manifests)
    assert res.verdict == "ok", res.reasons
    assert "    index_path: data/manifests/brain_fastmri.json\n" in res.text
    assert "validation_index_path" not in res.text
    assert "    type: random  # the partition owner\n" in res.text


FASTMRI_TEST = "    test_index_path: data/manifests/fastmri_brain_multicoil_val.json\n"


def _with_test_split(text: str, value: str = "0.15") -> str:
    return text.replace("  dataset_type: kspace\n", f"  dataset_type: kspace\n  test_split: {value}\n")


def test_a_test_manifest_beside_a_seeded_split_becomes_its_test_carve(manifests):
    """Owner ruling 2026-12-17: one seeded subject-grouped split of the one v1 file, the arm's
    own fractions kept, the separate test file dropped."""
    res = _rw(_with_test_split(_arm(FASTMRI_HALVES + FASTMRI_TEST, split="manifest")), manifests)
    assert res.verdict == "ok", res.reasons
    assert "    index_path: data/manifests/brain_fastmri.json\n" in res.text
    assert "validation_index_path" not in res.text and "test_index_path" not in res.text
    assert "    type: random  # the partition owner\n" in res.text
    assert "  enable_test_split: true\n" in res.text
    assert "    validation_fraction: 0.1\n" in res.text and "  test_split: 0.15\n" in res.text


@pytest.mark.parametrize(
    ("text", "missing"),
    [
        (_arm(FASTMRI_HALVES + FASTMRI_TEST, split="manifest"), "data.test_split"),
        (
            _with_test_split(_arm(FASTMRI_HALVES + FASTMRI_TEST, split="manifest")).replace(
                "    validation_fraction: 0.1\n", ""
            ),
            "data.split.validation_fraction",
        ),
    ],
)
def test_a_test_carve_without_declared_fractions_is_listed_not_defaulted(manifests, text, missing):
    res = _rw(text, manifests)
    assert res.verdict == "listed" and res.text is None
    assert f"declares no {missing}:" in res.reasons[0]


@pytest.mark.parametrize(
    ("text", "missing"),
    [
        (
            _with_test_split(_arm(FASTMRI_HALVES + FASTMRI_TEST, split="manifest")).replace(
                "    validation_fraction: 0.1\n", ""
            )
            + "other:\n  block:\n    validation_fraction: 0.1\n",
            "data.split.validation_fraction",
        ),
        (
            _arm(FASTMRI_HALVES + FASTMRI_TEST, split="manifest") + "other:\n  test_split: 0.15\n",
            "data.test_split",
        ),
    ],
)
def test_a_fraction_declared_under_another_block_is_not_the_arms_carve(manifests, text, missing):
    res = _rw(text, manifests)
    assert res.verdict == "listed" and res.text is None
    assert f"declares no {missing}:" in res.reasons[0]


def test_a_test_manifest_of_another_file_beside_a_seeded_split_is_listed(manifests):
    src = FASTMRI_HALVES + "    test_index_path: data/manifests/fastmri_knee_singlecoil_val.json\n"
    res = _rw(_with_test_split(_arm(src, split="manifest")), manifests)
    assert res.verdict == "listed"
    assert "is not a record set of brain_fastmri.json" in res.reasons[0]


def test_a_validation_manifest_beside_a_seeded_split_is_listed(manifests):
    src = "    index_path: data/manifests/fastmri_knee_singlecoil_split_train.json\n"
    src += "    validation_index_path: data/manifests/present.json\n"
    res = _rw(_arm(src, split="manifest"), manifests)
    assert res.verdict == "listed"
    assert "beside the seeded split of knee_fastmri.json" in res.reasons[0]


def test_a_manifest_that_exists_is_left_alone(manifests):
    res = _rw(_arm("    index_path: data/manifests/present.json\n"), manifests)
    assert res.verdict == "untouched" and res.text is None


def test_an_arm_not_at_config_v1_is_not_migrated_by_guess(manifests):
    res = _rw(_arm(M4RAW_PAIR, version="'6.0'"), manifests)
    assert res.verdict == "failed"
    assert "config_version '1.0'" in res.reasons[0]


def _cohort(tmp_path: Path) -> Path:
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    (cohort / "a.yaml").write_text(_arm(M4RAW_PAIR))
    (cohort / "b.yaml").write_text(_arm("    index_path: data/manifests/present.json\n"))
    return cohort


def test_dry_run_writes_nothing_and_leaves_no_candidate(tmp_path, manifests):
    cohort = _cohort(tmp_path)
    before = (cohort / "a.yaml").read_text()
    results = rp.run(cohort, apply=False, manifests=manifests, verify=lambda _p: None)
    assert [r.verdict for r in results] == ["ok"]
    assert (cohort / "a.yaml").read_text() == before
    assert sorted(p.name for p in cohort.iterdir()) == ["a.yaml", "b.yaml"]


def test_apply_writes_only_what_the_verifier_accepts(tmp_path, manifests):
    cohort = _cohort(tmp_path)
    seen = []

    def verify(candidate: Path) -> str | None:
        seen.append(candidate.read_text())
        return None

    rp.run(cohort, apply=True, manifests=manifests, verify=verify)
    assert (cohort / "a.yaml").read_text() == seen[0]
    assert "m4raw_data_slicechunked" in seen[0]


def test_an_arm_the_loader_refuses_is_not_written(tmp_path, manifests):
    cohort = _cohort(tmp_path)
    before = (cohort / "a.yaml").read_text()
    results = rp.run(
        cohort, apply=True, manifests=manifests, verify=lambda _p: "record 0 has no split_hint"
    )
    assert results[0].verdict == "failed"
    assert results[0].reasons == ["record 0 has no split_hint"]
    assert (cohort / "a.yaml").read_text() == before


def test_the_real_verifier_reports_a_config_that_does_not_load(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("config_version: '1.0'\nnot_a_block: 1\n")
    assert rp.verify_arm(bad)


def test_main_runs_one_cohort_and_exits_one_unless_every_arm_is_written(
    tmp_path, manifests, capsys
):
    cohort = _cohort(tmp_path)
    (cohort / "c.yaml").write_text(_arm("    index_path: data/manifests/mrixfields_train.json\n"))
    rc = rp.main([str(cohort), "--manifests", str(manifests)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "REFUSED" in out and "arm(s) name a retired manifest" in out
    with pytest.raises(SystemExit, match="not a directory"):
        rp.main([str(cohort / "a.yaml")])
