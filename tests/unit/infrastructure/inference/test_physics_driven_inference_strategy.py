"""``PhysicsDrivenInferenceStrategy``: its own DC loop and the predict-time ledger."""

from __future__ import annotations

import torch
from torch import nn

from spectramr.infrastructure.inference import predict_data_consistency as pdc
from spectramr.infrastructure.inference.physics_driven_inference_strategy import (
    PhysicsDrivenInferenceStrategy,
)
from spectramr.models.capabilities import ModelCapabilities


class _Identity(nn.Module):
    def forward(self, x):
        return x


def _register(monkeypatch):
    caps = ModelCapabilities(output_domain="kspace")
    monkeypatch.setitem(pdc.MODEL_REGISTRY, "stub", {"capabilities": caps})
    monkeypatch.setattr(
        pdc, "get_model_capabilities", lambda name: caps if name == "stub" else None
    )


def _cfg(apply_at_predict: bool, dc_enabled: bool = True):
    return {
        "physics": {
            "data_consistency": {
                "enabled": dc_enabled,
                "method": "hard",
                "apply_at_predict": apply_at_predict,
            }
        },
        "model": {"model_type": "stub"},
    }


def _batch():
    image = torch.randn(1, 1, 8, 8, dtype=torch.complex64)
    kspace = torch.randn(1, 1, 8, 8, dtype=torch.complex64)
    mask = torch.zeros(1, 1, 8, 8)
    mask[..., ::2] = 1.0
    return image, kspace, mask


class TestOwnLoopIsRecorded:
    def test_the_loop_notes_its_projection_so_the_hook_skips(self, monkeypatch):
        _register(monkeypatch)
        strategy = PhysicsDrivenInferenceStrategy(_Identity(), torch.device("cpu"), _cfg(True))
        assert strategy.predict_dc is not None and strategy.dc_enabled
        image, kspace, mask = _batch()

        strategy.predict_dc.begin()
        out, meta = strategy.run_inference(
            image, preprocess_metadata={"original_kspace": kspace, "mask": mask}
        )
        assert meta["dc_enabled"] is True
        assert strategy.predict_dc.applied_this_call
        assert strategy.predict_dc_provenance()["applied_by"] == {
            "PhysicsDrivenInferenceStrategy.run_inference": 1
        }

        projected = strategy._project_onto_measurement(out, mask=mask, measured_kspace=kspace)
        assert projected is out, "already pinned by the loop; the hook must not project again"
        assert strategy.predict_dc_provenance()["skipped_already_applied"] == 1

    def test_no_kspace_in_the_metadata_means_no_note(self, monkeypatch):
        """The loop applied nothing, so the hook is still owed a projection."""
        _register(monkeypatch)
        strategy = PhysicsDrivenInferenceStrategy(_Identity(), torch.device("cpu"), _cfg(True))
        image, _kspace, _mask = _batch()
        strategy.predict_dc.begin()
        strategy.run_inference(image, preprocess_metadata={})
        assert not strategy.predict_dc.applied_this_call

    def test_off_knob_keeps_the_loop_and_records_nothing(self):
        strategy = PhysicsDrivenInferenceStrategy(_Identity(), torch.device("cpu"), _cfg(False))
        assert strategy.predict_dc is None
        image, kspace, mask = _batch()
        out, meta = strategy.run_inference(
            image, preprocess_metadata={"original_kspace": kspace, "mask": mask}
        )
        assert meta["dc_enabled"] is True and out.shape == image.shape
        assert strategy.predict_dc_provenance() == {"apply_at_predict": False}


class TestOutputNormalizationIsPerSample:
    """One forward used to carry one slice, so ``[0, 1]`` scaling was per slice; batching must keep it."""

    @staticmethod
    def _rows():
        gen = torch.Generator().manual_seed(0)
        x = torch.randn(4, 2, 5, 5, generator=gen)
        return x * torch.tensor([1.0, 7.0, 0.1, 30.0]).view(-1, 1, 1, 1)

    @staticmethod
    def _strategy():
        strategy = object.__new__(PhysicsDrivenInferenceStrategy)
        strategy.physics_config = {}
        return strategy

    def test_a_batch_equals_its_rows_one_at_a_time(self):
        strategy, x = self._strategy(), self._rows()
        batched, _ = strategy.postprocess_output(x)
        single = torch.cat([strategy.postprocess_output(x[i : i + 1])[0] for i in range(len(x))])
        assert torch.equal(batched, single)

    def test_each_row_equals_the_one_slice_formula(self):
        strategy, x = self._strategy(), self._rows()
        batched, _ = strategy.postprocess_output(x)
        for i in range(len(x)):
            row = torch.sqrt(x[i : i + 1, 0:1] ** 2 + x[i : i + 1, 1:2] ** 2 + 1e-8)
            row = row - row.min()
            row = torch.clamp(row / (row.max() + 1e-8), 0.0, 1.0)
            assert torch.equal(batched[i : i + 1], row)
