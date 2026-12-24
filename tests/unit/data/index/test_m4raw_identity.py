"""Three identities live in one M4Raw file name, and conflating them inflates a bound.

M4Raw ships ``<patient>_<contrast><NN>.h5``. The patient is the **independence**
unit a risk certificate counts; ``(patient, contrast)`` is the repetition group
the NEX target averages; the trailing digits say which acquisition. Grouping on
the wrong one does not raise -- it produces a certificate that is too tight,
which is the failure #1707 describes.

The grouping rule was written twice before this module (the dataset's
``stem[:-2]`` and the manifest generator's ``file_id[:-2]``), so the drift test
below is not hypothetical.
"""

from __future__ import annotations

import math

import pytest

from spectramr.data.index.m4raw_identity import (
    M4RAW_CONTRASTS,
    M4RAW_REPETITIONS_BY_CONTRAST,
    NEX_AVERAGE_REPETITION,
    m4raw_patient,
    m4raw_release_patient,
    parse_m4raw_file_id,
    repetition_group_key,
)


class TestItParsesTheConvention:
    @pytest.mark.parametrize(
        ("file_id", "subject", "contrast", "repetition"),
        [
            ("2022061001_T101", "2022061001", "T1", "01"),
            ("2022061001_T202", "2022061001", "T2", "02"),
            ("2022061001_FLAIR01", "2022061001", "FLAIR", "01"),
            ("2022061002_T103", "2022061002", "T1", "03"),
        ],
    )
    def test_the_three_parts(
        self, file_id: str, subject: str, contrast: str, repetition: str
    ) -> None:
        identity = parse_m4raw_file_id(file_id)
        assert (identity.subject, identity.contrast, identity.repetition) == (
            subject,
            contrast,
            repetition,
        )

    def test_the_group_is_patient_and_contrast(self) -> None:
        """NOT the patient: the NEX target averages within one contrast."""
        assert parse_m4raw_file_id("2022061001_T101").repetition_group == "2022061001_T1"

    def test_two_contrasts_of_one_patient_share_a_subject(self) -> None:
        """The distinction the whole module exists for."""
        t1 = parse_m4raw_file_id("2022061001_T101")
        t2 = parse_m4raw_file_id("2022061001_T202")
        assert t1.subject == t2.subject
        assert t1.repetition_group != t2.repetition_group

    def test_a_nex_average_keeps_its_contrast_and_cannot_be_an_acquisition(self) -> None:
        """``nex_averaging`` names its output ``..._T100``; M4Raw counts from ``01``."""
        identity = parse_m4raw_file_id(f"2022061001_T1{NEX_AVERAGE_REPETITION}")
        assert (identity.subject, identity.contrast) == ("2022061001", "T1")
        assert identity.repetition == NEX_AVERAGE_REPETITION == "00"


class TestItDoesNotGuessOnUnparseableNames:
    """A wrong guess MERGES two patients; a refusal only splits one."""

    @pytest.mark.parametrize("file_id", ["odd", "ab", "x", ""])
    def test_a_short_name_is_its_own_group(self, file_id: str) -> None:
        identity = parse_m4raw_file_id(file_id)
        assert identity.subject == file_id
        assert identity.repetition_group == file_id
        assert identity.repetition == ""

    def test_a_non_numeric_suffix_is_not_read_as_a_repetition(self) -> None:
        identity = parse_m4raw_file_id("patient_scanAB")
        assert identity.repetition == ""
        assert identity.repetition_group == "patient_scanAB"

    def test_a_name_without_a_separator_claims_no_contrast(self) -> None:
        identity = parse_m4raw_file_id("abcdef01")
        assert identity.repetition == "01"
        assert identity.contrast == ""
        assert identity.subject == "abcdef"


class TestTheGroupingRuleHasOneOwner:
    """It was written twice, and `src/` cannot import `scripts/`, so the
    generator delegates to the package rather than mirroring it."""

    def test_the_manifest_generator_delegates(self) -> None:
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parents[4] / "scripts/data/regenerate_cluster_manifests.py"
        spec = importlib.util.spec_from_file_location("gen", path)
        assert spec is not None and spec.loader is not None
        generator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generator)
        for file_id in ("2022061001_T101", "2022061001_FLAIR02", "odd", "ab"):
            assert generator.repetition_group_key(file_id) == repetition_group_key(file_id)

    def test_the_dataset_uses_the_shared_key(self) -> None:
        import inspect

        from spectramr.data.m4raw import grouping

        source = inspect.getsource(grouping)
        assert "group_by_repetition(h5_files)" in source, "the dataset re-implements the rule"
        assert "_build_groups" not in source
        assert "[:-2]" not in source


class TestWhyTheUnitMatters:
    """The bound, not the grouping, is what a reader acts on."""

    @staticmethod
    def _corpus() -> list[str]:
        """M4Raw's shape: 128 patients x (T1 x3, T2 x3, FLAIR x2)."""
        return [
            f"{2022061000 + s}_{contrast}{rep:02d}"
            for s in range(1, 129)
            for contrast, reps in (("T1", 3), ("T2", 3), ("FLAIR", 2))
            for rep in range(1, reps + 1)
        ]

    @staticmethod
    def _half_width(n: int, delta: float = 0.05) -> float:
        return math.sqrt(0.5 * math.log(2 / delta) / n)

    def test_subjects_are_far_fewer_than_repetition_groups(self) -> None:
        corpus = self._corpus()
        subjects = {parse_m4raw_file_id(f).subject for f in corpus}
        groups = {parse_m4raw_file_id(f).repetition_group for f in corpus}
        assert len(subjects) == 128
        assert len(groups) == 384

    def test_the_wrong_unit_makes_the_certificate_look_tighter(self) -> None:
        """12x on slices, 1.7x on repetition groups -- neither of which raises."""
        corpus = self._corpus()
        subjects = len({parse_m4raw_file_id(f).subject for f in corpus})
        groups = len({parse_m4raw_file_id(f).repetition_group for f in corpus})
        slices = len(corpus) * 18
        assert self._half_width(subjects) > 1.7 * self._half_width(groups)
        assert self._half_width(subjects) > 10.0 * self._half_width(slices)


def test_group_by_repetition_buckets_sorts_and_keeps_singletons() -> None:
    from pathlib import Path

    from spectramr.data.index.m4raw_identity import group_by_repetition

    files = [Path(n) for n in ("a_T103.h5", "a_T101.h5", "a_T201.h5", "b_T101.h5", "a_T102.h5")]
    groups = group_by_repetition(files)

    assert groups == [
        [Path("a_T101.h5"), Path("a_T102.h5"), Path("a_T103.h5")],
        [Path("a_T201.h5")],
        [Path("b_T101.h5")],
    ]


class TestThePatientTheSplitKeysOn:
    def test_a_conventional_name_gives_its_patient(self) -> None:
        assert m4raw_patient("2022061003_FLAIR01") == "2022061003"
        assert m4raw_patient("2022061003_T1" + NEX_AVERAGE_REPETITION) == "2022061003"

    @pytest.mark.parametrize("file_id", ["2022061003", "2022061003_T1", "T101", "scan_a"])
    def test_a_name_the_degrading_parse_would_make_its_own_patient_raises(self, file_id) -> None:
        with pytest.raises(ValueError, match=repr(file_id)):
            m4raw_patient(file_id)


#: Real names of other datasets the undeclared k-space and image routes also index.
_NOT_M4RAW = [
    "file1000001",  # fastMRI knee
    "file_brain_AXT1_201_6002717",  # fastMRI brain
    "file_brain_AXFLAIR_200_6002425",
    "file_prostate_AXT2_0001",
    "sub-0001_ses-01",  # BIDS subject + session
    "sub-0001_ses-01_run-1_T1w",
    "sub-0011_ses-02_acq-highres_run-3_T1w",
    "scan_01",
    "2022_T101",  # a short synthetic patient
    "202206100_T101",  # nine digits
    "2022061001_T1",  # no counter
    "2022061001_T101_mask",
    "2022061001_PD01",  # not a shipped contrast
    "patient_a_T101",
    "2022061003_GRE",  # no counter
    "x2022061001_T101",
]


class TestTheReleaseNameAnUndeclaredIndexIsReadFor:
    @pytest.mark.parametrize("file_id", ["file_brain_AXT1_201_6002717", "sub-0001_ses-01"])
    def test_the_degrading_parse_reads_a_patient_into_other_datasets_names(self, file_id) -> None:
        # Why the inference uses a full match rather than this parse.
        assert parse_m4raw_file_id(file_id).contrast and m4raw_patient(file_id)

    @pytest.mark.parametrize(
        "file_id",
        [
            "2022061001_T101",
            "2022061001_T203",
            "2022061001_FLAIR02",
            "2022061001_T100",
            "2022061001_GRE01",
        ],
    )
    def test_a_release_name_gives_its_patient(self, file_id) -> None:
        assert m4raw_release_patient(file_id) == "2022061001"

    @pytest.mark.parametrize("file_id", _NOT_M4RAW)
    def test_any_other_name_gives_none(self, file_id) -> None:
        assert m4raw_release_patient(file_id) is None


def test_the_shipped_contrasts_are_the_repetition_table_keys() -> None:
    assert M4RAW_REPETITIONS_BY_CONTRAST == {"T1": 3, "T2": 3, "FLAIR": 2}
    assert frozenset(M4RAW_REPETITIONS_BY_CONTRAST) == M4RAW_CONTRASTS
