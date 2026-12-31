"""The fitted protocols: complete numbers, and no name taken for another."""

from dataclasses import replace

import pytest
import torch
from spectramr_io.patient_twin import tissue_table

from spectramr.infrastructure.physics.adjoint_sequence import (
    steady_state_ir_se_signal,
    steady_state_se_signal,
)
from spectramr.infrastructure.physics.low_field.displacement import EXPONENTS
from spectramr.infrastructure.physics.low_field.noise import VARIANCE_LAWS
from spectramr.infrastructure.physics.low_field.protocols import (
    FEATURES,
    LOW_FIELD_PROTOCOLS,
    TISSUES,
    low_field_protocol,
)


@pytest.mark.parametrize("name", sorted(LOW_FIELD_PROTOCOLS))
def test_every_protocol_is_complete(name):
    protocol = low_field_protocol(name)
    assert protocol.name == name
    for contrast, fit in protocol.contrasts.items():
        assert contrast.lower() in FEATURES
        fitted = fit.basis.startswith("regression")
        assert (protocol.people > 0) == fitted
        assert len(fit.displacement) == (len(EXPONENTS) if fitted else 0)
        assert ("displacement" in fit.not_measured) == (not fitted)
        assert fit.noise.law in VARIANCE_LAWS and fit.noise.people > 0
        assert fit.noise.row[0] == fit.noise.column[0] == fit.noise.slice[0] == 1.0


def test_unknown_names_raise():
    with pytest.raises(ValueError, match="unknown low-field protocol"):
        low_field_protocol("64mT")
    protocol = low_field_protocol("hyperfine_rc8_axial")
    with pytest.raises(ValueError, match="FLAIR"):
        protocol.contrast("FLAIR")
    with pytest.raises(ValueError, match="coefficients"):
        replace(protocol.contrast("T1w"), coefficients=(1.0,))


def test_no_label_belongs_to_two_tissues():
    labels = [v for group in TISSUES.values() for v in group]
    assert len(labels) == len(set(labels))


@pytest.mark.parametrize(
    ("contrast", "timing"),
    [("T1w", {"tr": 1200.0, "te": 20.0, "ti": 90.0}), ("T2w", {"tr": 2500.0, "te": 8 * 20.0})],
)
def test_the_47mt_contrasts_are_the_signal_equation_of_the_header(contrast, timing):
    names = (
        "white_matter", "cortical_grey", "deep_grey", "cerebellar_white", "cerebellar_grey",
        "white_matter", "ventricle", "csf",
    )  # fmt: skip
    protocol = low_field_protocol("osi2one_47mt_tse")
    at_field = {(r["name"], r["quantity"]): r["value"] for r in tissue_table(protocol.field_t)}
    density = {
        r["name"]: r["value"]
        for r in tissue_table()
        if r["quantity"] == "pd" and r["field_t"] == 3.0
    }
    t1, t2 = (torch.tensor([at_field[n, q] for n in names]) for q in ("t1", "t2"))
    signal = steady_state_ir_se_signal if "ti" in timing else steady_state_se_signal
    kinds = {k: torch.tensor(v) for k, v in timing.items()}
    s = signal(t1, t2, torch.tensor([density[n] for n in names]), **kinds)
    expected = [*(s / s[:2].mean()).tolist(), 0.0, 0.0, 0.0, 0.0]
    assert protocol.contrast(contrast).coefficients == pytest.approx(expected, abs=2e-4)
