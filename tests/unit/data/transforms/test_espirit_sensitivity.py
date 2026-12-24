"""Coil maps have to be produced by something, and be complex when they arrive.

`CoilCombineTransform` consumes a ``sensitivity`` key and the subject builder
can load maps from a manifest ``sensitivity_path``, but nothing computed them.
An arm whose objective needs the coil geometry had no route to it short of
precomputing files offline.

The half that is easy to get silently wrong is the dtype. The subject builder's
second branch stores ``sensitivity`` as ``sens_tensor.abs()``, and a magnitude
map is not merely lossy for a phase-sensitive consumer: ``I - s s^H`` with real
``s`` is a real projector, so it computes a different quantity with no error
anywhere. These tests pin that the complex map exists, that it is complex, and
that the magnitude spelling does not shadow it.
"""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.plane.project.espirit_sensitivity import ESPIRiTSensitivityTransform
from spectramr.infrastructure.physics.fft_ops import fft2c

pytestmark = pytest.mark.usefixtures("plane_draws")

_C, _S = 4, 64


def _subject() -> tio.Subject:
    torch.manual_seed(0)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, _S), torch.linspace(-1, 1, _S), indexing="ij")
    anatomy = ((xx**2 + yy**2) < 0.6).to(torch.complex64)
    centres = [(-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6), (0.6, 0.6)]
    sens = torch.stack([torch.exp(-((xx - a) ** 2 + (yy - b) ** 2)) for a, b in centres]).to(
        torch.complex64
    )
    sens = sens / sens.abs().pow(2).sum(0, keepdim=True).sqrt().clamp(min=1e-6)
    kspace = fft2c(sens * anatomy)
    interleaved = torch.zeros(2 * _C, _S, _S, 1)
    interleaved[0::2, ..., 0] = kspace.real
    interleaved[1::2, ..., 0] = kspace.imag
    return tio.Subject(kspace=tio.ScalarImage(tensor=interleaved))


class TestItProducesWhatConsumersNeed:
    def test_it_emits_both_spellings(self) -> None:
        out = ESPIRiTSensitivityTransform(acs_size=24)(_subject())
        assert "sensitivity_complex" in out
        assert "sensitivity" in out

    def test_the_complex_map_is_complex(self) -> None:
        """The whole point. A real map silently changes what a projector computes."""
        out = ESPIRiTSensitivityTransform(acs_size=24)(_subject())
        assert torch.is_complex(out["sensitivity_complex"].data)

    def test_the_magnitude_spelling_does_not_shadow_it(self) -> None:
        """Both keys, so a SENSE combine and a phase consumer each get theirs."""
        out = ESPIRiTSensitivityTransform(acs_size=24)(_subject())
        assert not torch.is_complex(out["sensitivity"].data)
        assert torch.allclose(out["sensitivity"].data, out["sensitivity_complex"].data.abs())

    def test_the_maps_are_unit_norm_inside_the_support(self) -> None:
        """ESPIRiT's eigenvectors are orthonormal; the soft weight tapers outside."""
        out = ESPIRiTSensitivityTransform(acs_size=24)(_subject())
        norm = out["sensitivity_complex"].data[..., 0].abs().pow(2).sum(0).sqrt()
        assert float(norm.max()) == pytest.approx(1.0, abs=0.02)
        assert float(norm.min()) == pytest.approx(0.0, abs=1e-5)

    def test_the_shape_matches_the_coil_count(self) -> None:
        out = ESPIRiTSensitivityTransform(acs_size=24)(_subject())
        assert out["sensitivity_complex"].data.shape == (_C, _S, _S, 1)


class TestItFailsLoudly:
    def test_no_kspace_raises_by_default(self) -> None:
        """Returning the subject untouched leaves a consumer's maps absent silently."""
        subject = tio.Subject(image=tio.ScalarImage(tensor=torch.randn(1, _S, _S, 1)))
        with pytest.raises(ValueError, match="no k-space"):
            ESPIRiTSensitivityTransform()(subject)

    def test_strict_false_is_an_explicit_opt_out(self) -> None:
        subject = tio.Subject(image=tio.ScalarImage(tensor=torch.randn(1, _S, _S, 1)))
        out = ESPIRiTSensitivityTransform(strict=False)(subject)
        assert "sensitivity_complex" not in out

    def test_combined_coils_raise(self) -> None:
        """An odd channel count means there is no array left to calibrate."""
        subject = tio.Subject(kspace=tio.ScalarImage(tensor=torch.randn(1, _S, _S, 1)))
        with pytest.raises(ValueError, match="already combined"):
            ESPIRiTSensitivityTransform()(subject)

    def test_an_undersized_acs_raises_rather_than_returning_a_bad_map(self) -> None:
        """`estimate_csm_espirit` names the minimum for the coil count and kernel."""
        with pytest.raises(ValueError, match="rank-deficient"):
            ESPIRiTSensitivityTransform(acs_size=8)(_subject())


class TestItIsReachableFromYaml:
    def test_it_is_registered(self) -> None:
        import subprocess
        import sys

        probe = (
            "import spectramr.data.chain.registry as r;"
            "import sys;"
            "sys.exit(0 if 'espirit_sensitivity' in r.list_transforms() else 1)"
        )
        result = subprocess.run([sys.executable, "-c", probe], capture_output=True, check=False)
        assert result.returncode == 0, (
            "espirit_sensitivity is not registered by importing "
            "spectramr.data.chain.registry alone, so no YAML can select it.\n"
            + result.stderr.decode()[-500:]
        )

    def test_it_declares_what_it_produces(self) -> None:
        """The registry's `produces` is what a reader checks before wiring an arm."""
        import spectramr.data.plane.project  # noqa: F401
        from spectramr.data.chain.registry import TRANSFORM_REGISTRY

        entry = TRANSFORM_REGISTRY["espirit_sensitivity"]
        assert set(entry.produces) == {"sensitivity", "sensitivity_complex"}


def test_the_mixin_prefers_the_complex_map() -> None:
    """End of the chain: a magnitude map reaching a phase consumer is the defect."""
    from spectramr.infrastructure.training.strategies.mixins.reconstruction import (
        ReconstructionMixin,
    )

    class _Probe(ReconstructionMixin):
        def __init__(self) -> None:
            self.env = None

        @property
        def state(self):
            class _Model:
                input_type = "kspace"

            class _Config:
                model = _Model()

            class _State:
                config = _Config()

            return _State()

    out = ESPIRiTSensitivityTransform(acs_size=24)(_subject())
    maps = out["sensitivity_complex"].data[..., 0].unsqueeze(0)
    raw = {"sensitivity_complex": maps, "sensitivity": maps.abs()}
    context = _Probe()._prepare_batch_context_reconstruction(
        torch.randn(1, 2 * _C, _S, _S), torch.randn(1, 2 * _C, _S, _S), batch=raw
    )
    picked = context.get("coil_sensitivities")
    assert picked is not None
    assert torch.is_complex(picked), "the magnitude spelling shadowed the complex one"


def _multislice_subject(depth: int) -> tio.Subject:
    """A volume whose slices carry DIFFERENT anatomy under one coil array."""
    torch.manual_seed(0)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, _S), torch.linspace(-1, 1, _S), indexing="ij")
    centres = [(-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6), (0.6, 0.6)]
    sens = torch.stack([torch.exp(-((xx - a) ** 2 + (yy - b) ** 2)) for a, b in centres]).to(
        torch.complex64
    )
    sens = sens / sens.abs().pow(2).sum(0, keepdim=True).sqrt().clamp(min=1e-6)
    interleaved = torch.zeros(2 * _C, _S, _S, depth)
    for d in range(depth):
        anatomy = ((xx**2 + yy**2) < 0.25 + 0.08 * d).to(torch.complex64)
        kspace = fft2c(sens * anatomy)
        interleaved[0::2, ..., d] = kspace.real
        interleaved[1::2, ..., d] = kspace.imag
    return tio.Subject(kspace=tio.ScalarImage(tensor=interleaved))


class TestEverySliceIsCalibrated:
    """A depth-1 map on a depth-D subject is not merely coarse -- it is fatal.

    TorchIO's sampler calls ``check_consistent_space`` before drawing a patch
    and raises when two images in a subject disagree about ``spatial_shape``, so
    a map that does not carry the source's depth crashes the loader rather than
    degrading. Coil sensitivities also genuinely vary along the slice axis, so
    broadcasting one slice's map over the volume would be wrong even if TorchIO
    tolerated it.
    """

    @pytest.mark.parametrize("depth", [1, 5])
    def test_the_maps_carry_the_source_depth(self, depth: int) -> None:
        out = ESPIRiTSensitivityTransform(acs_size=24)(_multislice_subject(depth))
        assert out["sensitivity_complex"].data.shape == (_C, _S, _S, depth)
        assert out["sensitivity"].data.shape == (_C, _S, _S, depth)

    def test_a_patch_sampler_accepts_the_subject(self) -> None:
        """The production path: `patch_size` is `[256, 256, 1]` on every n2n arm."""
        out = ESPIRiTSensitivityTransform(acs_size=24)(_multislice_subject(5))
        sampler = tio.data.UniformSampler(patch_size=(_S, _S, 1))
        patch = next(iter(sampler(out, num_patches=1)))
        assert patch["sensitivity_complex"].data.shape == (_C, _S, _S, 1)
        assert patch["kspace"].data.shape == (2 * _C, _S, _S, 1)

    def test_slices_get_their_own_maps(self) -> None:
        """Not the middle slice broadcast: differing anatomy gives differing maps."""
        out = ESPIRiTSensitivityTransform(acs_size=24)(_multislice_subject(5))
        maps = out["sensitivity_complex"].data
        assert not torch.allclose(maps[..., 0], maps[..., 4], atol=1e-3)

    def test_it_agrees_with_calibrating_one_slice_alone(self) -> None:
        """Batching over depth is an optimisation, not a different answer."""
        volume = _multislice_subject(5)
        batched = ESPIRiTSensitivityTransform(acs_size=24)(volume)["sensitivity_complex"].data
        alone = tio.Subject(
            kspace=tio.ScalarImage(tensor=volume["kspace"].data[..., 2:3].clone())
        )
        single = ESPIRiTSensitivityTransform(acs_size=24)(alone)["sensitivity_complex"].data
        assert torch.allclose(batched[..., 2:3], single, atol=1e-5)


def _published(calibration_tag: str = "acs_size=24;kernel_size=6;eigen_threshold=0.95"):
    """A subject whose loader already attached maps, as ``coil_maps_root`` does."""
    subject = _subject()
    maps = torch.full((_C, _S, _S, 1), 0.5 + 0.0j, dtype=torch.complex64)
    subject.add_image(tio.ScalarImage(tensor=maps), "sensitivity_complex")
    subject.add_image(tio.ScalarImage(tensor=maps.abs()), "sensitivity")
    subject["coil_maps_source"] = "file:/maps/2022061001_T1.pt"
    subject["coil_maps_calibration"] = calibration_tag
    return subject, maps


class TestPublishedMapsAreCheckedNotReplaced:
    """Under ``data.coil_maps_root`` the loader's maps win; this transform only checks."""

    def test_it_does_not_estimate_over_them(self, monkeypatch) -> None:
        import spectramr.infrastructure.physics.coil_sensitivity as coil_sensitivity

        monkeypatch.setattr(
            coil_sensitivity, "estimate_csm_espirit", lambda *a, **k: pytest.fail("estimated")
        )
        subject, maps = _published()
        out = ESPIRiTSensitivityTransform(acs_size=24)(subject)
        assert torch.equal(out["sensitivity_complex"].data, maps)

    def test_a_different_declared_calibration_raises(self) -> None:
        subject, _ = _published()
        with pytest.raises(ValueError, match="acs_size=32"):
            ESPIRiTSensitivityTransform(acs_size=32)(subject)

    def test_maps_of_another_array_raise(self) -> None:
        subject, _ = _published()
        subject.remove_image("sensitivity_complex")
        subject.add_image(
            tio.ScalarImage(tensor=torch.ones(_C + 2, _S, _S, 1, dtype=torch.complex64)),
            "sensitivity_complex",
        )
        with pytest.raises(ValueError, match="coil count"):
            ESPIRiTSensitivityTransform(acs_size=24)(subject)

    def test_unstamped_maps_are_still_re_estimated(self) -> None:
        """Only the loader's stamp opts out; a manifest-loaded map keeps today's path."""
        subject, maps = _published()
        del subject["coil_maps_source"]
        subject.update_attributes()
        out = ESPIRiTSensitivityTransform(acs_size=24)(subject)
        assert not torch.equal(out["sensitivity_complex"].data, maps)


def _identified(file_id: str, slice_index: int = 0) -> tio.Subject:
    subject = _subject()
    subject["source_path"] = f"/data/{file_id}.h5"
    subject["slice_index"] = torch.tensor(slice_index)
    return subject


def _counting(monkeypatch) -> list[int]:
    """Count real ESPIRiT estimates while still returning the real maps."""
    import spectramr.infrastructure.physics.coil_sensitivity as coil_sensitivity

    real = coil_sensitivity.estimate_csm_espirit
    calls: list[int] = []

    def _wrapped(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(coil_sensitivity, "estimate_csm_espirit", _wrapped)
    return calls


class TestMapsAreEstimatedOncePerScan:
    """The eigendecomposition is ~0.45 s per slice on one core; a re-load must not repeat it."""





    def test_a_negative_cache_size_raises(self) -> None:
        with pytest.raises(ValueError, match="cache_max_mb"):
            ESPIRiTSensitivityTransform(cache_max_mb=-1)



    def test_cached_maps_bit_identical(self) -> None:
        """A hit returns exactly a fresh estimate, and a caller's in-place edit cannot leak in."""
        cached = ESPIRiTSensitivityTransform(acs_size=24)
        first = cached(_identified("a"))
        reference = ESPIRiTSensitivityTransform(acs_size=24, cache_max_mb=0)(_identified("a"))
        first["sensitivity_complex"].data.mul_(0)
        first["sensitivity"].data.mul_(0)
        hit = cached(_identified("a"))
        for key in ("sensitivity_complex", "sensitivity"):
            assert torch.equal(hit[key].data, reference[key].data)

    def test_cache_dropped_on_pickle(self) -> None:
        """Loader workers receive a pickled transform; they start empty rather than copy maps."""
        import pickle

        transform = ESPIRiTSensitivityTransform(acs_size=24)
        transform(_identified("a"))
        assert transform.cached_scans == 1
        clone = pickle.loads(pickle.dumps(transform))
        assert clone.cached_scans == 0
        assert transform.cached_scans == 1
        assert clone.cache_max_mb == transform.cache_max_mb


class TestCalibrationSourceIsRecorded:
    """Rule 14: a masked-input calibration degrades the maps, so the artifact must say so."""

    def test_applied_record_states_calibration_source(self) -> None:
        """Read off a fresh instance: the snapshot reads the main-process copy, which never runs."""
        masked = ESPIRiTSensitivityTransform(acs_size=20, keys=["input"]).applied_record()
        assert masked["calibration_keys"] == "input"
        assert masked["calibrates_from_loader_masked_input"] == "always"
        default = ESPIRiTSensitivityTransform(acs_size=24).applied_record()
        assert default["calibrates_from_loader_masked_input"] == (
            "only when kspace_raw and kspace are absent"
        )
        full = ESPIRiTSensitivityTransform(keys=["kspace"]).applied_record()
        assert full["calibrates_from_loader_masked_input"] == "never"
        assert masked["calibration_window"] == "centre 20x20"

    def test_the_subject_carries_the_observed_source_and_acs_sampling(self) -> None:
        full = _subject()
        out = ESPIRiTSensitivityTransform(acs_size=24)(full)
        assert out["espirit_calibration_source"] == "kspace"
        assert float(out["espirit_acs_sampled_fraction"]) == pytest.approx(1.0)

        masked = _subject()
        data = masked["kspace"].data.clone()
        data[:, :, ::2] = 0  # every other row, through the centre window
        masked.add_image(tio.ScalarImage(tensor=data), "input")
        out = ESPIRiTSensitivityTransform(acs_size=24, keys=["input"])(masked)
        assert out["espirit_calibration_source"] == "input"
        assert float(out["espirit_acs_sampled_fraction"]) == pytest.approx(0.5)
