"""Planted violations for ``noise_prewhitening_is_white``."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.validation.witness.checks import noise_whitening_checks as nwc
from spectramr.infrastructure.validation.witness.subject import WitnessSubject


def _subject(source):
    ssdu = None if source is None else SimpleNamespace(noise_covariance=source)
    return WitnessSubject.for_audit(None, SimpleNamespace(training=SimpleNamespace(ssdu=ssdu)))


def test_the_committed_covariance_is_green():
    verdict = nwc.noise_prewhitening_is_white(_subject("committed_m4raw"))
    assert verdict.passed is True


@pytest.mark.parametrize("source", [None, "white"])
def test_an_arm_without_a_covariance_is_not_applicable(source):
    verdict = nwc.noise_prewhitening_is_white(_subject(source))
    assert verdict.passed is True and "not applicable" in verdict.message


def test_an_arm_without_a_training_block_does_not_crash():
    subject = WitnessSubject.for_audit(None, SimpleNamespace())
    assert nwc.noise_prewhitening_is_white(subject).passed is True


def test_an_identity_claimed_whitener_on_a_coloured_covariance_is_red(monkeypatch):
    from spectramr.infrastructure.physics import coil_noise_model as cnm

    real = cnm.CoilNoiseModel.from_covariance
    bad = lambda cov, **kw: cnm.CoilNoiseModel(  # noqa: E731
        real(cov).covariance,
        torch.eye(4, dtype=torch.complex64),
        torch.eye(4, dtype=torch.complex64),
    )
    monkeypatch.setattr(nwc.CoilNoiseModel, "from_covariance", staticmethod(bad))
    verdict = nwc.noise_prewhitening_is_white(_subject("committed_m4raw"))
    assert verdict.passed is False and "deviates" in verdict.message
    assert verdict.yaml_keys == ("training.ssdu.noise_covariance",)


def test_a_non_psd_covariance_is_red(monkeypatch):
    bad = torch.diag(torch.tensor([1.0, -1.0, 1.0, 1.0], dtype=torch.complex128))
    monkeypatch.setattr(nwc, "noise_covariance_matrix", lambda source: bad)
    assert nwc.noise_prewhitening_is_white(_subject("committed_m4raw")).passed is False


def test_whitening_defect_pins_the_five_percent_limit():
    cov = torch.eye(4, dtype=torch.complex128)
    assert nwc.whitening_defect(cov, torch.eye(4)) is None
    assert nwc.whitening_defect(cov, 1.1 * torch.eye(4)) is not None


def test_registered_from_a_cold_import_of_the_witness_package():
    code = (
        "import spectramr.infrastructure.validation.witness.checks as c, pkgutil, importlib;"
        "[importlib.import_module(f'{c.__name__}.{m.name}') for m in pkgutil.iter_modules(c.__path__)];"
        "from spectramr.infrastructure.validation.witness.registry import get_witness_registry as g;"
        "print(g().get('noise_prewhitening_is_white') is not None)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True"
