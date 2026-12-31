"""Tests for ``synthesize_pseudo_gt`` — NEX merge + ESPIRiT, with map reuse.

The multi-rep merge is NEX (complex k-space averaging) and the coil maps are
ESPIRiT. For sim->real transfer the single-rep *degraded* must reuse the
NEX-merged reference's maps (one shared coil operator) rather than re-estimate
from a single noisy rep — exercised here via the optional ``smaps`` argument.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import spectramr.data.kspace_volume_stack as kio
import spectramr.data.pseudo_gt_reference as pgt
import spectramr.infrastructure.physics.coil_sensitivity as csm_mod
from tests.utils.fake_cuda_backend import FakeCudaBackend, FakeOutOfMemoryError, replace_backend


@pytest.fixture()
def fake_kspace(monkeypatch):
    """Patch the H5 loader to return a deterministic (S, C, H, W) k-space."""
    torch.manual_seed(0)
    ks = torch.complex(
        torch.randn(3, 2, 8, 8), torch.randn(3, 2, 8, 8)
    )  # 3 slices, 2 coils

    def _load(_path: Path) -> torch.Tensor:
        return ks

    _stub_h5(monkeypatch, _load)
    return ks


def test_nex_merge_averages_reps_in_kspace(fake_kspace, monkeypatch) -> None:
    # Track the k-space ESPIRiT is handed: it must be the rep-average (NEX), and
    # synthesize must return finite outputs of the right shape.
    seen = {}

    def _fake_espirit(kspace, num_coils, **_):
        seen["kspace"] = kspace
        return torch.ones_like(kspace)

    monkeypatch.setattr(csm_mod, "estimate_csm_espirit", _fake_espirit)
    coil_images, smaps, x_gt_mag, p99 = pgt.synthesize_pseudo_gt(
        [Path("r1.h5"), Path("r2.h5")]
    )
    assert coil_images.shape == (1, 2, 8, 8) and coil_images.is_complex()
    assert smaps.shape == (1, 2, 8, 8)
    assert x_gt_mag.shape == (1, 1, 8, 8)
    assert torch.isfinite(x_gt_mag).all()
    # ESPIRiT saw the NEX-merged k-space (mean over reps of the same slice).
    assert "kspace" in seen and seen["kspace"].shape == (1, 2, 8, 8)


def test_provided_smaps_are_reused_not_reestimated(fake_kspace, monkeypatch) -> None:
    called = {"n": 0}

    def _fake_espirit(kspace, num_coils, **_):
        called["n"] += 1
        return torch.ones_like(kspace)

    monkeypatch.setattr(csm_mod, "estimate_csm_espirit", _fake_espirit)
    ref_smaps = torch.ones(1, 2, 8, 8, dtype=torch.complex64) * 4.0
    _ci, smaps, _mag, _p99 = pgt.synthesize_pseudo_gt([Path("r1.h5")], smaps=ref_smaps)
    # ESPIRiT must NOT run, and the provided maps are returned verbatim.
    assert called["n"] == 0
    assert torch.equal(smaps, ref_smaps)


def test_provided_smaps_shape_mismatch_raises(fake_kspace) -> None:
    bad = torch.ones(1, 5, 8, 8, dtype=torch.complex64)  # wrong coil count
    with pytest.raises(ValueError, match="smaps shape"):
        pgt.synthesize_pseudo_gt([Path("r1.h5")], smaps=bad)


def test_espirit_failure_raises_and_never_substitutes_rss(fake_kspace, monkeypatch) -> None:
    """#521: RSS maps are a second ground truth, so a failed ESPIRiT stops the run."""

    def _boom(kspace, num_coils, **_):
        raise RuntimeError("linalg: cusolver unavailable")

    def _rss(*_a, **_k):
        raise AssertionError("RSS must not be substituted")

    monkeypatch.setattr(csm_mod, "estimate_csm_espirit", _boom)
    monkeypatch.setattr(csm_mod, "estimate_csm_rss", _rss)
    with pytest.raises(RuntimeError, match="ESPIRiT coil-map estimation failed"):
        pgt.synthesize_pseudo_gt([Path("r1.h5"), Path("r2.h5")])


def test_reference_is_cropped_to_the_recon_fov(monkeypatch) -> None:
    """#609: readout oversampling (640 x 320 encoded, 320 x 320 recon) is not graded."""
    torch.manual_seed(0)
    ks = torch.complex(torch.randn(3, 2, 16, 8), torch.randn(3, 2, 16, 8))
    _stub_h5(monkeypatch, lambda _p: ks, recon_matrix=(8, 8))
    seen = {}

    def _espirit(kspace, num_coils, **_):
        seen["shape"] = tuple(kspace.shape)
        return torch.ones_like(kspace)

    monkeypatch.setattr(csm_mod, "estimate_csm_espirit", _espirit)
    coil_images, smaps, mag, _p99 = pgt.synthesize_pseudo_gt([Path("r1.h5")])
    assert seen["shape"] == (1, 2, 16, 8), "maps are estimated on the full encoded grid"
    assert coil_images.shape == smaps.shape == (1, 2, 8, 8)
    assert mag.shape == (1, 1, 8, 8)
    from spectramr.infrastructure.physics.fft_ops import ifft2c

    assert torch.equal(coil_images, ifft2c(ks[1:2])[..., 4:12, :])
    # The cropped maps are reusable on a second, uncropped acquisition of the group.
    again = pgt.synthesize_pseudo_gt([Path("r1.h5")], smaps=smaps)
    assert torch.equal(again[0], coil_images)


def test_a_grid_without_oversampling_is_untouched(fake_kspace, monkeypatch) -> None:
    monkeypatch.setattr(csm_mod, "estimate_csm_espirit", lambda k, num_coils, **_: torch.ones_like(k))
    monkeypatch.setattr(kio, "read_header_tags", lambda _p: {"recon_matrix": (8, 8)})
    monkeypatch.setattr(pgt, "read_header_tags", lambda _p: {"recon_matrix": (8, 8)})
    with_header = pgt.synthesize_pseudo_gt([Path("r1.h5")])
    monkeypatch.setattr(kio, "read_header_tags", lambda _p: {})
    monkeypatch.setattr(pgt, "read_header_tags", lambda _p: {})
    without = pgt.synthesize_pseudo_gt([Path("r1.h5")])
    assert all(torch.equal(a, b) for a, b in zip(with_header, without, strict=True))


class TestEspiritOomKeepsOneGroundTruth:
    """#521: a CUDA OOM must change the DEVICE, never the ESTIMATOR.

    On the 2026-07-25 fastMRI-brain run ESPIRiT OOM'd on 7 of 76 volumes and
    each one silently became RSS, so the cohort's leaderboard was computed over
    two incompatible definitions of x_gt with nothing recording which volume
    used which. The OOM itself is not ESPIRiT's fault -- the log shows 23-27 GiB
    already held by the sweep, with ESPIRiT asking for the last ~1.9 GiB -- so
    re-running the same estimator on host RAM keeps the contract intact.
    """

    @pytest.fixture(autouse=True)
    def _fake_cuda_backend(self):
        previous = replace_backend(FakeCudaBackend())
        try:
            yield
        finally:
            replace_backend(previous)

    @staticmethod
    def _oom_once(monkeypatch):
        """ESPIRiT that OOMs on its first call and succeeds thereafter."""
        calls: list[torch.device] = []

        def _espirit(kspace, num_coils, **_):
            calls.append(kspace.device)
            if len(calls) == 1:
                raise FakeOutOfMemoryError("CUDA out of memory (synthetic)")
            return torch.ones_like(kspace)

        monkeypatch.setattr(csm_mod, "estimate_csm_espirit", _espirit)
        return calls

    def test_oom_retries_espirit_instead_of_substituting_rss(
        self, fake_kspace, monkeypatch
    ) -> None:
        calls = self._oom_once(monkeypatch)
        rss_calls = {"n": 0}

        def _rss(kspace, num_coils, **_):
            rss_calls["n"] += 1
            return torch.ones_like(kspace)

        monkeypatch.setattr(csm_mod, "estimate_csm_rss", _rss)
        _ci, smaps, x_gt_mag, _p99 = pgt.synthesize_pseudo_gt([Path("r1.h5")])

        assert len(calls) == 2, "ESPIRiT must be retried, not abandoned"
        assert rss_calls["n"] == 0, "RSS is a different ground truth — never on OOM"
        assert smaps.shape == (1, 2, 8, 8)
        assert torch.isfinite(x_gt_mag).all()

    def test_retry_runs_on_cpu(self, fake_kspace, monkeypatch) -> None:
        calls = self._oom_once(monkeypatch)
        pgt.synthesize_pseudo_gt([Path("r1.h5")])

        assert calls[1].type == "cpu", "the retry must move the computation to host"

    def test_returned_maps_stay_on_the_input_device(
        self, fake_kspace, monkeypatch
    ) -> None:
        """The retry is an implementation detail; callers see the input device."""
        self._oom_once(monkeypatch)
        coil_images, smaps, _mag, _p99 = pgt.synthesize_pseudo_gt([Path("r1.h5")])

        assert smaps.device == coil_images.device

    def test_oom_is_reported_not_swallowed(
        self, fake_kspace, monkeypatch, caplog
    ) -> None:
        self._oom_once(monkeypatch)
        with caplog.at_level("WARNING", logger="spectramr"):
            pgt.synthesize_pseudo_gt([Path("r1.h5")])

        msgs = [r.getMessage() for r in caplog.records]
        assert any("out of CUDA memory" in m and "CPU" in m for m in msgs)
        assert not any(
            "falling back to RSS" in m for m in msgs
        ), "the OOM path must not claim an RSS substitution"


def test_synthesize_does_not_pin_global_linalg_backend(
    fake_kspace, monkeypatch
) -> None:
    """synthesize_pseudo_gt must NOT mutate the process-global cuSOLVER linalg
    backend.

    The old ``preferred_linalg_library("cusolver")`` pin forced the failing
    batched-complex eigh path (~33 GiB workspace for the (H*W, C, C) Gram →
    CUSOLVER_STATUS_INVALID_VALUE / OOM) and leaked that sticky global setting
    to the whole process. The eigh now runs in
    spectramr_io (``native_linalg.hermitian_eigh``), so no global pin
    is needed — and pinning a process-wide backend from a GT helper is a side
    effect we do not want.
    """
    calls = []

    def _spy(*args):
        calls.append(args)
        return "default"  # mimic the getter form

    monkeypatch.setattr(torch.backends.cuda, "preferred_linalg_library", _spy)

    def _fake_espirit(kspace, num_coils, **_):
        return torch.ones_like(kspace)

    monkeypatch.setattr(csm_mod, "estimate_csm_espirit", _fake_espirit)
    pgt.synthesize_pseudo_gt([Path("r1.h5"), Path("r2.h5")])

    assert calls == [], (
        "synthesize_pseudo_gt must not call preferred_linalg_library; " f"got {calls}"
    )


def test_high_coil_count_grows_acs_to_stay_full_rank(monkeypatch) -> None:
    """A many-coil fully-sampled reference must enlarge the ESPIRiT ACS so the
    calibration stays full-rank instead of silently falling back to RSS (#309).

    fastMRI brain has 12- and 16-coil volumes; the historical 24x24 ACS is
    rank-deficient there (n_patches < kernel^2 * coils), so ESPIRiT would drop to
    RSS and produce a materially different x_gt.
    """
    torch.manual_seed(0)
    n_coils, h, w = 16, 48, 48
    ks = torch.complex(torch.randn(3, n_coils, h, w), torch.randn(3, n_coils, h, w))
    _stub_h5(monkeypatch, lambda _p: ks)

    seen: dict = {}

    def _fake_espirit(kspace, num_coils, **kw):
        seen.update(kw)
        return torch.ones_like(kspace)

    monkeypatch.setattr(csm_mod, "estimate_csm_espirit", _fake_espirit)
    pgt.synthesize_pseudo_gt([Path("r1.h5")])

    acs, kernel = seen["acs_size"], seen["kernel_size"]
    n_patches = (acs - kernel + 1) ** 2
    assert (
        n_patches >= kernel * kernel * n_coils
    ), f"acs_size={acs} still rank-deficient for {n_coils} coils"
    assert acs > 24, "ACS must grow above the 24x24 default for 16 coils"


def _stub_h5(monkeypatch, load_full, recon_matrix=None):
    """Patch BOTH H5 seams from a single full-volume loader.

    ``synthesize_pseudo_gt`` probes each rep's shape from the HDF5 header and
    then reads only the target slice (#616), so a stub that patches only
    ``load_kspace_from_h5`` leaves the probe hitting the real filesystem —
    which is what these tests did before the two-pass read landed. Deriving
    both seams from one function keeps them consistent by construction rather
    than by two stubs that agree until someone edits one.
    """

    def _shape(path: Path) -> tuple[int, ...]:
        return tuple(load_full(path).shape)

    def _load(path: Path, slice_index: int | None = None):
        volume = load_full(path)
        return volume if slice_index is None else volume[slice_index]

    monkeypatch.setattr(kio, "kspace_shape_from_h5", _shape)
    monkeypatch.setattr(kio, "load_kspace_from_h5", _load)
    tags = {} if recon_matrix is None else {"recon_matrix": recon_matrix}
    monkeypatch.setattr(kio, "read_header_tags", lambda _path: tags)
    monkeypatch.setattr(pgt, "read_header_tags", lambda _path: tags)


def _per_path_loader(coils_by_stem: dict[str, int], h: int = 8, w: int = 8, s: int = 3):
    """Build a ``load_kspace_from_h5`` stub returning a per-file coil count.

    Genuine NEX repetitions share one receive array, so a group whose reps carry
    *different* coil counts is not a valid NEX set. This lets a test feed exactly
    that malformed group (the [20, C, H, W] vs [16, C, H, W] cluster crash).
    """
    torch.manual_seed(0)

    def _load(path: Path) -> torch.Tensor:
        c = coils_by_stem[path.stem]
        return torch.complex(torch.randn(s, c, h, w), torch.randn(s, c, h, w))

    return _load


def test_heterogeneous_reps_keep_majority_subset_and_warn(monkeypatch, caplog) -> None:
    """A group mixing coil counts must NOT crash ``torch.stack``; it keeps the
    largest coil-consistent subset for the NEX average and WARNS about the drop.

    Regression for the cluster crash ``stack expects each tensor to be equal
    size, but got [20, 768, 396] and [16, 768, 396]``: reps with different coil
    counts are not valid NEX repetitions (coil c of a 20-coil scan is a different
    physical element than coil c of a 16-coil scan), so averaging across the
    mismatch is physically meaningless. The maximal consistent subset is the
    honest NEX set; dropped reps are named at WARNING (no silent facade, #16).
    """
    _stub_h5(monkeypatch, _per_path_loader({"r1": 4, "r2": 4, "r3": 4, "r4": 8}))
    seen: dict = {}

    def _fake_espirit(kspace, num_coils, **_):
        seen["kspace"] = kspace
        return torch.ones_like(kspace)

    monkeypatch.setattr(csm_mod, "estimate_csm_espirit", _fake_espirit)
    with caplog.at_level("WARNING", logger="spectramr"):
        coil_images, smaps, x_gt_mag, _p99 = pgt.synthesize_pseudo_gt(
            [Path("r1.h5"), Path("r2.h5"), Path("r3.h5"), Path("r4.h5")]
        )

    # Majority (3x 4-coil) wins over the lone 8-coil intruder; the average and
    # ESPIRiT both see the 4-coil consistent subset, not the 8-coil rep.
    assert coil_images.shape == (1, 4, 8, 8)
    assert smaps.shape == (1, 4, 8, 8)
    assert x_gt_mag.shape == (1, 1, 8, 8)
    assert torch.isfinite(x_gt_mag).all()
    assert seen["kspace"].shape == (1, 4, 8, 8)
    msgs = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any(
        "r4" in m and ("coil" in m.lower() or "NEX" in m) for m in msgs
    ), f"the dropped 8-coil rep must be named at WARNING; got {msgs}"


def test_two_reps_different_coils_no_crash(monkeypatch, caplog) -> None:
    """The exact 2-rep cluster case (a 1-1 coil-count tie) must not crash.

    With no coil-count majority the reference degrades to a single fully-sampled
    acquisition (a legitimate, lower-SNR reference); the tie is broken toward the
    richer coil encoding and the choice is announced at WARNING, never silent.
    """
    _stub_h5(monkeypatch, _per_path_loader({"r1": 4, "r2": 8}))
    monkeypatch.setattr(
        csm_mod,
        "estimate_csm_espirit",
        lambda kspace, num_coils, **_: torch.ones_like(kspace),
    )
    with caplog.at_level("WARNING", logger="spectramr"):
        coil_images, _smaps, x_gt_mag, _p99 = pgt.synthesize_pseudo_gt(
            [Path("r1.h5"), Path("r2.h5")]
        )
    assert coil_images.shape == (1, 8, 8, 8)  # tie broken toward more coils
    assert torch.isfinite(x_gt_mag).all()
    assert any(r.levelname == "WARNING" for r in caplog.records)


def test_low_coil_count_keeps_default_acs(monkeypatch) -> None:
    """Low-coil references (incl. 4-coil M4Raw) keep acs_size=24 unchanged so the
    pseudo-GT stays numerically comparable to prior runs."""
    torch.manual_seed(0)
    n_coils, h, w = 4, 64, 64
    ks = torch.complex(torch.randn(2, n_coils, h, w), torch.randn(2, n_coils, h, w))
    _stub_h5(monkeypatch, lambda _p: ks)

    seen: dict = {}

    def _fake_espirit(kspace, num_coils, **kw):
        seen.update(kw)
        return torch.ones_like(kspace)

    monkeypatch.setattr(csm_mod, "estimate_csm_espirit", _fake_espirit)
    pgt.synthesize_pseudo_gt([Path("r1.h5")])
    assert seen["acs_size"] == 24


def _drifted_reps(phases: tuple[float, ...]) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """One ``(Coils, H, W)`` truth and noiseless copies at per-rep global phase offsets."""
    gen = torch.Generator().manual_seed(7)
    truth = torch.complex(torch.randn(4, 16, 16, generator=gen), torch.randn(4, 16, 16, generator=gen))
    return truth, [truth * torch.exp(torch.tensor(1j * p)) for p in phases]


def test_nex_merge_survives_phase_drift() -> None:
    """Receiver phase drift between repetitions must not cancel the NEX mean (#1863)."""
    from spectramr.infrastructure.physics.m4raw_pseudo_gt import nex_merge

    truth, reps = _drifted_reps((0.0, 1.2, -0.7, 2.5))
    merged, kept = nex_merge(reps, [Path(f"r{i}.h5") for i in range(4)])
    assert len(kept) == 4
    ratio = merged.abs().mean() / truth.abs().mean()
    assert abs(float(ratio) - 1.0) < 0.05, f"|mean| / |truth| = {float(ratio):.3f}"


def test_nex_merge_equals_loader_phase_aligned_mean() -> None:
    """The pseudo-GT reference and the loader's NEX target share one reduction."""
    from spectramr.data.nex_averaging import reduce_reps as _average_reps
    from spectramr.infrastructure.physics.m4raw_pseudo_gt import nex_merge

    _, reps = _drifted_reps((0.3, -1.1, 2.0))
    gen = torch.Generator().manual_seed(11)
    reps = [r + 0.1 * torch.complex(torch.randn(r.shape, generator=gen), torch.randn(r.shape, generator=gen)) for r in reps]
    merged, _ = nex_merge(reps, [Path(f"r{i}.h5") for i in range(3)])
    torch.testing.assert_close(merged, _average_reps(reps, "phase_aligned_mean"), rtol=0, atol=0)


def test_every_exported_name_exists() -> None:
    assert [n for n in pgt.__all__ if not hasattr(pgt, n)] == []


_M4RAW_SEQUENCE = (
    "<ns0:sequenceParameters><ns0:TR>500.0</ns0:TR><ns0:TR>600</ns0:TR><ns0:TE>18.4</ns0:TE>"
    "<ns0:TI>0.0</ns0:TI><ns0:flipAngle_deg>180.0</ns0:flipAngle_deg>"
    "<ns0:echo_train_length>2</ns0:echo_train_length><ns0:echo_spacing>16.3ms</ns0:echo_spacing>"
    "<ns0:sequence_type>SpinEcho_TRA</ns0:sequence_type></ns0:sequenceParameters>"
)


def _m4raw_header() -> str:
    from tests.fixtures import m4raw_phantom as ph

    return ph.header().decode().replace("</ns0:ismrmrdHeader>", _M4RAW_SEQUENCE + "</ns0:ismrmrdHeader>")


def test_parse_acquisition_header_equals_the_fields_of_an_m4raw_shaped_header() -> None:
    from spectramr.infrastructure.physics.m4raw_pseudo_gt import parse_acquisition_header
    from tests.fixtures import m4raw_phantom as ph

    fov = ph.PIXEL_MM * ph.SIZE
    assert parse_acquisition_header(_m4raw_header()) == {
        "TR": 500.0,
        "TE": 18.4,
        "TI": 0.0,
        "flip_angle": 180.0,
        "echo_train_length": 2.0,
        "echo_spacing": 16.3,
        "sequence_type": "SpinEcho_TRA",
        "encoded_matrix": (ph.SIZE, ph.SIZE),
        "recon_matrix": (ph.SIZE, ph.SIZE),
        "fov_mm": (fov, fov, ph.SLICE_MM),
    }


def test_parse_acquisition_header_reads_a_namespace_less_header() -> None:
    from spectramr.infrastructure.physics.m4raw_pseudo_gt import parse_acquisition_header

    xml = _m4raw_header().replace("ns0:", "").replace(" xmlns:ns0=", " xmlns=")
    assert parse_acquisition_header(xml)["TE"] == 18.4


@pytest.mark.parametrize(
    "text",
    [
        "<ismrmrdHeader>",
        "<ismrmrdHeader><sequenceParameters><TR>fast</TR></sequenceParameters></ismrmrdHeader>",
    ],
)
def test_parse_acquisition_header_raises_on_a_malformed_header(text) -> None:
    from spectramr.infrastructure.physics.m4raw_pseudo_gt import parse_acquisition_header

    with pytest.raises(ValueError):
        parse_acquisition_header(text)
