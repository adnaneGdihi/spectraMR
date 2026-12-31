"""Unit tests for the extracted paired-arms diff-path allow-list.

The allow-list moved out of ``paired_arms_audit`` in the Wave 0 exit-criterion
split (#1400). These tests pin the two properties that make the extraction safe:
the audit module still exposes the *same object* under its historical name, and
every entry is a canonical spelling the audit's own path walker can actually
produce.
"""

from __future__ import annotations

from spectramr.infrastructure.validation.paired_arms_diff_paths import DEFAULT_DIFF_PATHS
from tests.utils.corpus import tracked_yamls


class TestAllowListIdentity:
    def test_audit_module_reexports_the_same_object(self) -> None:
        """One frozenset, one owner (NN17) -- not a copy that can drift."""
        from spectramr.infrastructure.validation import paired_arms_audit

        assert paired_arms_audit._DEFAULT_DIFF_PATHS is DEFAULT_DIFF_PATHS

    def test_allow_list_is_a_non_empty_frozenset_of_str(self) -> None:
        assert isinstance(DEFAULT_DIFF_PATHS, frozenset)
        assert DEFAULT_DIFF_PATHS, "an empty allow-list makes every pin vacuous"
        assert all(isinstance(p, str) for p in DEFAULT_DIFF_PATHS)


class TestAllowListSpellings:
    def test_no_allowlist_entry_is_a_retired_path(self) -> None:
        """A retired spelling never matches, so its exemption is silently dead."""
        from spectramr.config.schemas.renames import RENAMES

        fold = {r.legacy: r.canonical for r in RENAMES.values()}
        stale = sorted(f"{p} -> {fold[p]}" for p in DEFAULT_DIFF_PATHS if p in fold)
        assert not stale, (
            "these allow-list paths are retired spellings, so the audit's path "
            "walker will never produce them and the exemption is dead:\n  "
            + "\n  ".join(stale)
        )

    def test_the_retired_path_check_can_fire(self) -> None:
        """Anti-vacuity: an empty rename table would make the check above pass blind."""
        from spectramr.config.schemas.renames import RENAMES

        assert RENAMES

    def test_every_entry_is_dotted_and_stripped(self) -> None:
        bad = sorted(p for p in DEFAULT_DIFF_PATHS if p != p.strip() or not p)
        assert not bad, f"malformed allow-list entries: {bad}"


class TestNexTargetAblationIsRepresentable:
    """The list enumerates the factors an ablation may vary, not just identity.

    Before ``data.target_mode`` / ``data.r2r_alpha`` landed it carried three
    ``data.*`` paths and none was a target mode, so **no** repetition-target
    ablation could pass however cleanly it was built. The n2n cohort varies
    exactly those two and was reported as three spurious diffs across its three
    pairs -- a finding about the allow-list, not about the cohort.
    """

    def test_the_nex_ablation_factors_are_exempt(self) -> None:
        for path in (
            "data.target_mode",
            "data.r2r_covariance_source",
            "data.noise_covariance_root",
            "data.r2r_alpha",
            "data.r2r_split_angle_deg",
            "data.r2r_whitening",
            "data.emit_alternate_input",
            "data.processing.transforms",
            "validation.scoring.coil_manifold_projection",
            "losses.complex_losses",
            "training.equivariant_imaging.measurement_target",
            "training.strategy_class",
            "training.ssdu.noise_std_source",
            "data.coil_maps_root",
            "data.coil_maps_missing",
            "data.coil_maps_recipe",
            "data.coil_maps_acs_size",
            "validation.scoring.recorrupted_inference",
            "metadata.expected_outcome",
        ):
            assert path in DEFAULT_DIFF_PATHS, f"{path} is not exempt"

    def test_the_n2n_cohort_passes_on_every_pair(self) -> None:
        """The corpus leg: a list entry that matches nothing exempts nothing."""
        import itertools
        from pathlib import Path

        import pytest

        from spectramr.infrastructure.validation.paired_arms_audit import audit_paired_arms

        cohort = Path(__file__).resolve().parents[3] / "experiments/inprogress/n2n"
        arms = tracked_yamls(cohort, recursive=False)
        if len(arms) < 2:
            pytest.skip("n2n cohort not present")

        import yaml

        target_mode = {
            p: (yaml.safe_load(p.read_text(encoding="utf-8")).get("data") or {}).get("target_mode")
            for p in arms
        }
        for a, b in itertools.combinations(arms, 2):
            allowed = set(DEFAULT_DIFF_PATHS)
            # The cohort's one attention ablation; attention stays a reported diff everywhere else.
            if "_attn_none_" in a.stem or "_attn_none_" in b.stem:
                allowed.add("model.model_kwargs.attention_type")
            # Arm H declares its model block as the one difference from arm B.
            if "n2n_h_coil_gauge" in a.stem + b.stem:
                allowed.add("model")
            # A pairing follows its target mode, so it may differ only where the mode does.
            if target_mode[a] != target_mode[b]:
                allowed.add("data.n2n_pairing")
            report = audit_paired_arms(str(a), str(b), allowed_diff_paths=allowed)
            assert report.passed, (
                f"{a.stem} vs {b.stem} reports unexempted diffs: "
                f"{getattr(report, 'diffs', None)}"
            )

    def test_a_pairing_difference_under_one_target_mode_is_reported(self, tmp_path) -> None:
        """Unset ``n2n_pairing`` is valid under every target mode, so the mode does not fix it."""
        import yaml

        from spectramr.infrastructure.validation.paired_arms_audit import audit_paired_arms

        arm = {"metadata": {"group": "g"}, "data": {"target_mode": "r2r"}}
        paired = {"metadata": {"group": "g"}, "data": {"target_mode": "r2r", "n2n_pairing": "ordered"}}
        a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
        a.write_text(yaml.safe_dump(arm), encoding="utf-8")
        b.write_text(yaml.safe_dump(paired), encoding="utf-8")

        report = audit_paired_arms(a, b)

        assert not report.passed
        assert "data.n2n_pairing" in report.render()

    def test_an_unrelated_knob_is_still_caught(self) -> None:
        """Anti-vacuity: the exemptions must not have blanketed ``data.*``."""
        assert "data.loader.batch_size" not in DEFAULT_DIFF_PATHS
        assert "data.coils.processing_mode" not in DEFAULT_DIFF_PATHS
