"""The extractors and the decider the health_check_manifest Bend law binds to."""

from __future__ import annotations

from spectramr.infrastructure.validation.witness.checks.meta_orphan_checks import (
    KNOWN_INERT,
    defined_check_methods,
    invoked_check_sequence,
    orphan_verdict,
)


def test_it_actually_parsed_a_realistic_number_of_checks():
    """An empty extraction would make every check look orphaned, or none."""
    defined, invoked = defined_check_methods(), set(invoked_check_sequence())
    assert len(defined) > 100, f"only found {len(defined)} check_* methods"
    assert len(invoked & defined) > 100, "the AST walk found almost no wired calls"


def test_every_allowlist_entry_is_a_real_method():
    defined = defined_check_methods()
    for name in KNOWN_INERT:
        assert name in defined, f"KNOWN_INERT names {name!r}, which does not exist"


def test_deleted_validation_image_domain_check_stays_gone():
    # The diffusion strategy's image-domain-only guard superseded it; it was never invoked.
    assert "check_validation_image_domain_safe" not in defined_check_methods()


def test_the_sequence_keeps_repeats_and_source_order():
    """A set hides a repeated call, and ast.walk is breadth-first, not source order."""
    source = (
        "def run_all_checks(self, config):\n"
        "    if config:\n"
        "        r.append(self.check_b(config))\n"
        "    r.append(self.check_a(config))\n"
        "    r.append(self.check_b(config))\n"
    )
    assert invoked_check_sequence(source) == ["check_b", "check_a", "check_b"]
    live = invoked_check_sequence()
    assert len(live) == len(set(live))


def test_orphan_verdict_splits_orphans_from_stale_entries():
    orphaned, stale = orphan_verdict(
        {"check_a", "check_b", "check_c"}, {"check_a", "check_c"}, {"check_c", "check_gone"}
    )
    assert orphaned == {"check_b"} and stale == {"check_c", "check_gone"}


def test_a_check_defined_on_a_mixin_is_collected_and_invoked():
    """The checker is composed of mixins; the extractor must see methods the class inherits."""
    from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker

    assert "check_domain_alignment" not in vars(ConfigHealthChecker)
    assert "check_domain_alignment" in defined_check_methods()
    assert "check_domain_alignment" in set(invoked_check_sequence())
