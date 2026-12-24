"""Tests for the new→legacy coil-processing sync.

When a user authors the unified ``physics.coil_processing`` block, the loader
projects its *compression* axis onto the still-first-class legacy
``data.coil_processing_mode`` knob that ``FastMRISubjectBuilder._apply_coil_processing``
actually executes — so the new block drives the battle-tested per-sample path
without reimplementation or double-apply (pitfall #15).

The sync is opt-in (no-op when the new block is absent) and silent: there is NO
legacy→new migration and NO deprecation warning, so the ~200 existing YAMLs that
use ``data.coil_processing_mode`` / ``physics.coil_sensitivity`` load unchanged.
``data.coil_processing_mode`` is the live mechanism, not a deprecated one.
"""


import pytest

from spectramr.config.schemas.loader import (
    _derive_coil_processing_from_legacy,
    _sync_coil_processing_to_legacy,
)


def _bridges(raw):
    """The two bridges in the order settings load runs them."""
    return _sync_coil_processing_to_legacy(_derive_coil_processing_from_legacy(raw))

# ---------------------------------------------------------------------------
# _derive_coil_processing_from_legacy — legacy mode → full 4-axis block.
# ---------------------------------------------------------------------------

_EXPECTED_AXES = {
    "none": ("none", "none", "kspace", "complex"),
    "flatten": ("none", "none", "kspace", "real_interleaved"),
    "svd": ("svd", "none", "kspace", "real_interleaved"),
    "magnitude": ("none", "rss", "source", "magnitude"),
    "rss": ("none", "rss", "kspace", "real_interleaved"),
    "rss_image": ("none", "rss", "image", "magnitude"),
}


@pytest.mark.parametrize("mode,axes", list(_EXPECTED_AXES.items()))
def test_derive_each_legacy_mode(mode, axes):
    raw = {"data": {"coil_processing_mode": mode, "num_virtual_coils": 3}}
    out = _derive_coil_processing_from_legacy(raw)
    cp = out["physics"]["coil_processing"]
    comp, comb, dom, ch = axes
    assert cp["compression"]["method"] == comp
    assert cp["combine"]["method"] == comb
    assert cp["output"]["domain"] == dom
    assert cp["output"]["channels"] == ch
    if comp == "svd":
        assert cp["compression"]["num_virtual_coils"] == 3


def test_derive_noop_without_mode():
    raw = {"data": {"loader": {"batch_size": 4}}}
    out = _derive_coil_processing_from_legacy(dict(raw))
    assert "physics" not in out or "coil_processing" not in out.get("physics", {})


def test_derive_merges_partial_block_user_wins():
    # The already-migrated partial block (compression only) gets completed with
    # the svd-derived combine/output, but the user's compression sub-block wins.
    raw = {
        "data": {"coils": {"processing_mode": "svd", "num_virtual_coils": 1}},
        "physics": {
            "coil_processing": {
                "compression": {"method": "svd", "num_virtual_coils": 8}
            }
        },
    }
    out = _derive_coil_processing_from_legacy(raw)
    cp = out["physics"]["coil_processing"]
    assert cp["compression"]["num_virtual_coils"] == 8  # user wins
    assert cp["combine"]["method"] == "none"  # filled from svd derivation
    assert cp["output"]["channels"] == "real_interleaved"  # filled


def test_derive_user_output_override_wins():
    # A user who wants svd to keep complex coils (a NEW combo) overrides output.
    raw = {
        "data": {"coils": {"processing_mode": "svd", "num_virtual_coils": 4}},
        "physics": {
            "coil_processing": {"output": {"channels": "complex"}}
        },
    }
    out = _derive_coil_processing_from_legacy(raw)
    cp = out["physics"]["coil_processing"]
    assert cp["compression"]["method"] == "svd"  # filled
    assert cp["output"]["channels"] == "complex"  # user override wins



def test_sync_svd_sets_legacy_mode_and_coils():
    raw = {
        "physics": {
            "coil_processing": {
                "compression": {"method": "svd", "num_virtual_coils": 6}
            }
        }
    }
    out = _sync_coil_processing_to_legacy(raw)
    assert out["data"]["coils"]["processing_mode"] == "svd"
    assert out["data"]["coils"]["num_virtual_coils"] == 6


def test_sync_svd_default_coils_when_unspecified():
    raw = {"physics": {"coil_processing": {"compression": {"method": "svd"}}}}
    out = _sync_coil_processing_to_legacy(raw)
    assert out["data"]["coils"]["processing_mode"] == "svd"
    # num_virtual_coils not forced — left to the schema default downstream.
    assert "num_virtual_coils" not in out["data"]
    # calibration_lines not forced when unspecified (full-FoV default).
    assert "svd_calibration_lines" not in out["data"]


def test_sync_svd_calibration_lines():
    raw = {
        "physics": {
            "coil_processing": {
                "compression": {
                    "method": "svd",
                    "num_virtual_coils": 6,
                    "calibration_lines": 24,
                }
            }
        }
    }
    out = _sync_coil_processing_to_legacy(raw)
    assert out["data"]["coils"]["processing_mode"] == "svd"
    assert out["data"]["coils"]["num_virtual_coils"] == 6
    assert out["data"]["coils"]["svd_calibration_lines"] == 24


def test_sync_refuses_a_declared_mode_the_block_does_not_derive():
    raw = {
        "data": {"coil_processing_mode": "rss"},
        "physics": {
            "coil_processing": {"compression": {"method": "svd", "num_virtual_coils": 2}}
        },
    }
    with pytest.raises(ValueError, match=r"disagrees with physics\.coil_processing"):
        _bridges(raw)


@pytest.mark.parametrize(
    ("block", "mode"),
    [
        ({"output": {"channels": "real_interleaved"}}, "flatten"),
        ({"combine": {"method": "rss"}, "output": {"domain": "image", "channels": "magnitude"}}, "rss_image"),
        ({"combine": {"method": "rss"}, "output": {"domain": "source", "channels": "magnitude"}}, "magnitude"),
    ],
)
def test_sync_derives_an_undeclared_mode_from_the_block(block, mode):
    out = _bridges({"physics": {"coil_processing": block}})
    assert out["data"]["coils"]["processing_mode"] == mode


def test_sync_a_block_without_a_legacy_mode_keeps_the_declared_one():
    raw = {
        "data": {"coils": {"processing_mode": "none"}},
        "physics": {"coil_processing": {"output": {"domain": "image", "channels": "real_interleaved"}}},
    }
    out = _bridges(raw)
    assert out["data"]["coils"]["processing_mode"] == "none"


def test_sync_none_leaves_legacy_mode_untouched():
    raw = {
        "data": {"coil_processing_mode": "rss"},
        "physics": {"coil_processing": {"compression": {"method": "none"}}},
    }
    out = _bridges(raw)
    # Reads back the LEGACY spelling on purpose. Every other case here asserts
    # the canonical `data.coils.processing_mode`, because that is where the sync
    # writes; this one asserts the input is passed through UNTOUCHED, so it must
    # read the key the input used. The fold happens later, in the loader.
    assert out["data"]["coil_processing_mode"] == "rss"
    assert "coils" not in out["data"], "method=none must not synthesise a block"


def test_sync_gcc_raises_not_implemented():
    raw = {"physics": {"coil_processing": {"compression": {"method": "gcc"}}}}
    with pytest.raises(NotImplementedError, match="gcc"):
        _sync_coil_processing_to_legacy(raw)


def test_sync_noop_without_new_block():
    raw = {"data": {"coils": {"processing_mode": "svd"}}}
    out = _sync_coil_processing_to_legacy(dict(raw))
    assert out == raw


def test_sync_noop_without_physics_block():
    raw = {"data": {"loader": {"batch_size": 4}}}
    out = _sync_coil_processing_to_legacy(dict(raw))
    assert out == raw


def test_sync_creates_data_block_when_absent():
    raw = {
        "physics": {
            "coil_processing": {"compression": {"method": "svd", "num_virtual_coils": 3}}
        }
    }
    out = _sync_coil_processing_to_legacy(raw)
    assert out["data"]["coils"]["processing_mode"] == "svd"
    assert out["data"]["coils"]["num_virtual_coils"] == 3


def test_sync_does_not_warn():
    """The sync must be silent — spectramr.* DeprecationWarnings are errors in
    tests, so a warning here would break every legacy config that loads."""
    import warnings

    raw = {"physics": {"coil_processing": {"compression": {"method": "svd"}}}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning → failure
        _sync_coil_processing_to_legacy(raw)


class TestTheDeriveReaderFollowsTheDrain:
    """`_derive_coil_processing_from_legacy` must see a drained arm's key.

    It runs BEFORE the rename fold, so a drained arm presents only
    `data.coils.processing_mode`. Reading the legacy spelling alone makes the
    derive silently no-op — and because the derive is what CREATES the
    `physics` block, the whole block goes missing rather than one key. That is
    a resolved-document change produced by a rewrite that is supposed to be a
    no-op; the drain oracle caught it on
    `physics_driven/experiment_53_multi_echo_b0_fit.yaml`.
    """

    def test_the_canonical_spelling_drives_the_derive(self):
        raw = {"data": {"coils": {"processing_mode": "svd"}}}
        out = _derive_coil_processing_from_legacy(raw)
        assert out["physics"]["coil_processing"]["compression"]["method"] == "svd"

    def test_the_legacy_spelling_still_drives_it(self):
        """Un-drained cohorts must keep working: 58 of 59 still spell it this
        way, so losing this leg would break far more than it fixed."""
        raw = {"data": {"coil_processing_mode": "svd"}}
        out = _derive_coil_processing_from_legacy(raw)
        assert out["physics"]["coil_processing"]["compression"]["method"] == "svd"

    def test_the_canonical_spelling_wins_when_both_are_present(self):
        """Matches the fold: the canonical path is the resolved one."""
        raw = {
            "data": {
                "coils": {"processing_mode": "svd"},
                "coil_processing_mode": "rss",
            }
        }
        out = _derive_coil_processing_from_legacy(raw)
        assert out["physics"]["coil_processing"]["compression"]["method"] == "svd"

    def test_neither_spelling_is_still_a_no_op(self):
        """Anti-vacuity: a reader that built `physics` unconditionally would
        satisfy every assertion above and change every arm in the corpus."""
        raw = {"data": {"dataset_type": "nifti"}}
        assert "physics" not in _derive_coil_processing_from_legacy(raw)

    def test_the_svd_knobs_follow_the_drain_too(self):
        """`processing_mode` was not the only legacy read in this function.

        `num_virtual_coils` and `svd_calibration_lines` fold to `data.coils.*`
        as well, and fixing only the mode left them silently falling back to
        the schema default — an arm asking for 1 virtual coil resolved to 4.
        The drain oracle caught it on 24 arms across three cohorts AFTER the
        mode fix had already landed, which is why all three now route through
        one reader instead of three lookups that have to be remembered
        separately.
        """
        raw = {
            "data": {
                "coils": {
                    "processing_mode": "svd",
                    "num_virtual_coils": 1,
                    "svd_calibration_lines": 12,
                }
            }
        }
        comp = _derive_coil_processing_from_legacy(raw)["physics"]["coil_processing"][
            "compression"
        ]
        assert comp["num_virtual_coils"] == 1
        assert comp["calibration_lines"] == 12

    def test_the_legacy_svd_knobs_still_work(self):
        """Un-drained roots (active/, validated/, training/) still spell these
        flat, so losing this leg would break far more than it fixed."""
        raw = {
            "data": {
                "coil_processing_mode": "svd",
                "num_virtual_coils": 1,
                "svd_calibration_lines": 12,
            }
        }
        comp = _derive_coil_processing_from_legacy(raw)["physics"]["coil_processing"][
            "compression"
        ]
        assert comp["num_virtual_coils"] == 1
        assert comp["calibration_lines"] == 12

    def test_the_default_still_applies_when_neither_declares_it(self):
        """Anti-vacuity: a reader returning None would satisfy neither
        assertion above but could still look correct in isolation."""
        raw = {"data": {"coils": {"processing_mode": "svd"}}}
        comp = _derive_coil_processing_from_legacy(raw)["physics"]["coil_processing"][
            "compression"
        ]
        assert comp["num_virtual_coils"] == 4


# ---------------------------------------------------------------------------
# Declared coil mode vs the block: refused at load time, on the bridged document.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,method",
    [("svd", "none"), ("none", "svd"), ("rss", "svd"), ("svd", "gcc")],
)
def test_refuses_mode_and_compression_block_that_disagree(mode, method):
    raw = {
        "data": {"coils": {"processing_mode": mode}},
        "physics": {"coil_processing": {"compression": {"method": method}}},
    }
    with pytest.raises(ValueError, match=r"disagrees with physics\.coil_processing"):
        _bridges(raw)


def test_refuses_legacy_spelling_of_the_declared_mode():
    raw = {
        "data": {"coil_processing_mode": "svd"},
        "physics": {"coil_processing": {"compression": {"method": "none"}}},
    }
    with pytest.raises(ValueError, match="disagrees"):
        _bridges(raw)


@pytest.mark.parametrize(
    "raw",
    [
        {"data": {"coils": {"processing_mode": "svd"}}},
        {"data": {"coils": {"processing_mode": "svd"}},
         "physics": {"coil_processing": {"compression": {"method": "svd"}}}},
        {"data": {"coils": {"processing_mode": "rss"}},
         "physics": {"coil_processing": {"combine": {"method": "rss"}}}},
        {"data": {"coils": {"processing_mode": "none"}},
         "physics": {"coil_processing": {"compression": {"method": "none"}}}},
        {"physics": {"coil_processing": {"compression": {"method": "svd"}}}},
    ],
)
def test_agreeing_or_undeclared_shapes_pass(raw):
    _bridges(raw)


def test_loading_a_disagreeing_arm_raises(tmp_path):
    import yaml

    from spectramr.config.settings import TrainingSettings

    arm = "experiments/inprogress/novel_2026/breakthrough_galois_qsm.yaml"
    with open(arm, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    # The shape the 25 stale arms declared: svd mode, rss block.
    raw["physics"] = {"coil_processing": {"compression": {"method": "none"}, "combine": {"method": "rss"}}}
    planted = tmp_path / "planted.yaml"
    planted.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=r"disagrees with physics\.coil_processing"):
        TrainingSettings.from_yaml(str(planted))
