"""The one predicate the settings and the loader share for 'the loader builds the line mask'."""

from spectramr.config.schemas import loader_mask_rules


def test_only_a_cartesian_undersampled_arm_without_the_twin_is_masked():
    rule = loader_mask_rules.loader_builds_line_mask
    assert rule(4.0, "cartesian", False)
    assert not rule(1.0, "cartesian", False)
    assert not rule(4.0, "radial", False)
    assert not rule(4.0, None, False)
    assert not rule(4.0, "cartesian", True)
