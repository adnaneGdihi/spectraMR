"""The precomputed Sigma_n store: exact round trip, refused mismatches, and the loader reads it (#3117)."""

from __future__ import annotations

import pytest
import torch

from spectramr.data.m4raw.noise_covariance_store import (
    NoiseCovarianceMismatchError,
    NoiseCovarianceMissingError,
    NoiseCovarianceStore,
    covariance_key,
    read_covariances,
    write_covariances,
)
from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset
from tests.fixtures import m4raw_slice_volumes as vols


def _cov(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(4, 4, dtype=torch.complex64, generator=g)
    return a @ a.conj().T


def test_the_covariance_round_trips_exactly(tmp_path) -> None:
    cov = _cov(0)
    write_covariances(tmp_path, {"2022061001_T1": ("2022061001_T101.h5", cov)}, "band")
    (name, back) = read_covariances(tmp_path, "band")["2022061001_T1"]
    assert name == "2022061001_T101.h5"
    assert back.dtype == torch.complex64 and torch.equal(back, cov)


def test_a_store_fitted_under_another_policy_is_refused(tmp_path) -> None:
    write_covariances(tmp_path, {"k": ("k01.h5", _cov(0))}, "band")
    with pytest.raises(NoiseCovarianceMismatchError, match="support_policy"):
        read_covariances(tmp_path, "acs")


def test_an_empty_root_is_an_error_not_an_empty_cache(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="precompute_m4raw_noise_covariance"):
        NoiseCovarianceStore.declared(tmp_path, "raise", "band")


def test_missing_and_mismatched_groups(tmp_path) -> None:
    groups = {covariance_key("p_T101.h5"): ("p_T101.h5", _cov(1))}
    with pytest.raises(NoiseCovarianceMissingError):
        NoiseCovarianceStore(groups, "raise").get("/x/q_T101.h5")
    assert NoiseCovarianceStore(groups, "fit").get("/x/q_T101.h5") is None
    with pytest.raises(NoiseCovarianceMismatchError, match="fits it"):
        NoiseCovarianceStore(groups, "raise").get("/x/p_T102.h5")
    with pytest.raises(ValueError, match="noise_covariance_missing"):
        NoiseCovarianceStore(groups, "estimate")


_WHITENED = {"single_contrast": True, "coil_processing_mode": "none", "slice_level_records": True}




def test_publishing_without_a_store_raises(tmp_path) -> None:
    files = vols.write_group(tmp_path, "2022061001", seed=1)
    with pytest.raises(ValueError, match="starve the loader"):
        M4RawRepetitionDataset(files, publish_noise_covariance=True, **_WHITENED)


def test_an_unwhitened_split_publishes_nothing_new(tmp_path) -> None:
    files = vols.write_group(tmp_path, "2022061001", seed=1)
    assert "noise_covariance" not in M4RawRepetitionDataset(files, **_WHITENED)[0]


class _StoreDataset(torch.utils.data.Dataset):
    def __init__(self, store: NoiseCovarianceStore) -> None:
        self.store = store

    def __len__(self) -> int:
        return 1

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.store.get(f"/x/g{i}_T101.h5")


def test_a_full_store_reaches_a_forkserver_worker() -> None:
    """366 per-group tensors cost 366 descriptors; forkserver sends at most 256 ("too many fds")."""
    groups = {covariance_key(f"g{i}_T101.h5"): (f"g{i}_T101.h5", _cov(i)) for i in range(300)}
    loader = torch.utils.data.DataLoader(
        _StoreDataset(NoiseCovarianceStore(groups, "raise")),
        num_workers=1,
        multiprocessing_context="forkserver",
    )
    assert torch.equal(next(iter(loader))[0], _cov(0))
