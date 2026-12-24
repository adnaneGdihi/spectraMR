"""The prefetch-depth resolvers the plane director reads (moved from the retired PrefetchingQueue tests)."""

from __future__ import annotations

import pytest

from spectramr.data.plane_spec.prefetch_policy import (
    TORCH_DEFAULT_PREFETCH,
    resolve_plain_prefetch,
    resolve_subject_prefetch,
)


class TestResolveSubjectPrefetch:
    def test_auto_covers_one_refill(self) -> None:
        # The issue's arm: 100 / 4 = 25 subjects per refill over 4 workers.
        assert (
            resolve_subject_prefetch("auto", queue_length=100, samples_per_volume=4, num_workers=4)
            == 7
        )

    def test_auto_rounds_partial_subjects_up(self) -> None:
        # 10 / 3 -> 4 subjects (the last one partially), over 1 worker.
        assert (
            resolve_subject_prefetch("auto", queue_length=10, samples_per_volume=3, num_workers=1)
            == 4
        )

    def test_auto_never_goes_below_torch_default(self) -> None:
        got = resolve_subject_prefetch("auto", queue_length=8, samples_per_volume=8, num_workers=4)
        assert got == TORCH_DEFAULT_PREFETCH

    def test_explicit_int_is_used_verbatim(self) -> None:
        assert (
            resolve_subject_prefetch(1, queue_length=100, samples_per_volume=4, num_workers=4) == 1
        )

    @pytest.mark.parametrize("setting", ["auto", 5])
    def test_zero_workers_resolves_to_none(self, setting: object) -> None:
        assert (
            resolve_subject_prefetch(setting, queue_length=100, samples_per_volume=4, num_workers=0)
            is None
        )

    @pytest.mark.parametrize("bad", ["AUTO", "fast", "3", True, False, 0, -1, 2.5, None])
    def test_unknown_values_raise(self, bad: object) -> None:
        with pytest.raises(ValueError, match="prefetch_factor"):
            resolve_subject_prefetch(bad, queue_length=100, samples_per_volume=4, num_workers=4)

    def test_unknown_value_raises_even_without_workers(self) -> None:
        with pytest.raises(ValueError, match="prefetch_factor"):
            resolve_subject_prefetch("fast", queue_length=100, samples_per_volume=4, num_workers=0)


class TestResolvePlainPrefetch:
    def test_auto_is_torchs_default(self) -> None:
        assert resolve_plain_prefetch("auto") == TORCH_DEFAULT_PREFETCH

    def test_explicit_int_is_used_verbatim(self) -> None:
        assert resolve_plain_prefetch(1) == 1
        assert resolve_plain_prefetch(4) == 4

    @pytest.mark.parametrize("bad", ["AUTO", "fast", True, 0, -1, 2.5, None])
    def test_unknown_values_raise(self, bad: object) -> None:
        with pytest.raises(ValueError, match="prefetch_factor"):
            resolve_plain_prefetch(bad)
