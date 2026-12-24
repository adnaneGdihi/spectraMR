"""The marker-basis conditioning check reads the basis tensor through the data layer."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from spectramr.infrastructure.validation.config_health.markers import MarkerHealthChecks


def _check(path, monkeypatch):
    monkeypatch.setattr(
        MarkerHealthChecks, "_resolve_marker_basis_path", staticmethod(lambda c: path)
    )
    return MarkerHealthChecks().check_marker_subspace_conditioning(
        SimpleNamespace(), kappa_max=10.0
    )


def test_a_dict_basis_is_read_by_key_and_conditioned(tmp_path, monkeypatch) -> None:
    torch.save({"basis": torch.eye(3), "meta": {"n": 3}}, tmp_path / "b.pt")
    result = _check(str(tmp_path / "b.pt"), monkeypatch)
    assert result.passed, result.message
    torch.save(torch.diag(torch.tensor([1.0, 1e-3])), tmp_path / "ill.pt")
    assert not _check(str(tmp_path / "ill.pt"), monkeypatch).passed


def test_a_file_without_a_basis_tensor_is_reported_not_raised(tmp_path, monkeypatch) -> None:
    torch.save({"other": torch.ones(2)}, tmp_path / "x.pt")
    result = _check(str(tmp_path / "x.pt"), monkeypatch)
    assert not result.passed and "no root tensor" in result.message
