"""SPEC-LIFECYCLE-001 F11: select-and-apply per volume, through the infer batch predictor."""

from pathlib import Path

import pytest
import torch

from spectramr.config.schemas.adapter_bank import AdapterBankConfig, AdapterKey
from spectramr.infrastructure.inference.adapter_bank import AdapterBank, AdapterMismatchError
from spectramr.infrastructure.inference.adapter_switch import AdapterSwitcher, scan_meta_from_batch
from spectramr.infrastructure.inference.predict_rung import RungServer
from spectramr.models.lora import LoRALayer
from tests.fixtures.adapter_bank_files import tiny_model, write_bank_adapter

pytestmark = pytest.mark.unit


def _bank(tmp_path, override=None):
    write_bank_adapter(tmp_path / "t15.pt", AdapterKey(field_strength_t=1.5), 1)
    write_bank_adapter(tmp_path / "t3.pt", AdapterKey(field_strength_t=3.0), 2)
    cfg = AdapterBankConfig(path=str(tmp_path), match_on=["field"], override=override)
    return AdapterBank.build(cfg)


def test_scan_meta_unwraps_a_batch_of_one_and_rounds_float32_fields():
    batch = {"field_strength": torch.tensor([0.55]), "vendor": ["siemens"], "other": 1}
    assert scan_meta_from_batch(batch) == {"field_strength": 0.55, "vendor": "siemens"}


def test_the_adapter_follows_the_volume_and_a_slice_of_one_volume_does_not_reload(tmp_path):
    model = tiny_model(0)
    sw = AdapterSwitcher(_bank(tmp_path), model)
    x = torch.randn(2, 6)
    outs = {}
    for volume, tesla in (("v1", 1.5), ("v2", 3.0), ("v1", 1.5)):
        sw.activate(volume, {"field_strength": torch.tensor([tesla])})
        outs.setdefault(volume, []).append(model(x))
    assert not torch.allclose(outs["v1"][0], outs["v2"][0], atol=1e-3)
    assert torch.allclose(outs["v1"][0], outs["v1"][1], atol=1e-5)
    assert sw.summary()["volumes"]["v2"]["adapter"].endswith("t3.pt")
    swaps = sw._current
    sw.activate("v1", {})  # same volume as the last call: the batch is not read again
    assert sw._current == swaps


def test_a_scan_no_adapter_matches_raises_before_any_forward(tmp_path):
    sw = AdapterSwitcher(_bank(tmp_path), tiny_model(0))
    with pytest.raises(AdapterMismatchError, match=r"field=7\.0"):
        sw.activate("v", {"field_strength": torch.tensor([7.0])})


def test_an_override_applies_to_every_volume_and_is_stamped(tmp_path):
    model = tiny_model(0)
    sw = AdapterSwitcher(_bank(tmp_path, override="t15.pt"), model)
    sw.activate("v", {"field_strength": torch.tensor([7.0])})
    assert sw.summary()["volumes"]["v"]["override"] == "t15.pt"
    assert any(isinstance(m, LoRALayer) for m in model.modules())


def test_the_batch_predictor_selects_and_applies_per_volume(tmp_path, monkeypatch):
    # The infer route: the real closure `run_inference_pipeline` hands the director.
    from types import SimpleNamespace

    import spectramr.pipelines.infer as infer_mod
    from spectramr.pipelines.infer import _batch_predictor

    # Conditioning and contrast resolution are orthogonal to the adapter and read the config.
    monkeypatch.setattr(infer_mod, "_predict_conditioning", lambda *a, **k: None)
    monkeypatch.setattr(infer_mod, "_predict_contrast", lambda *a, **k: None)

    model = tiny_model(0)
    strategy = SimpleNamespace(
        infer_single=lambda x, **kw: model(x),
        settings_kwargs=lambda settings: {},
        sample_kwargs=lambda batch: {},
        loader_input_channels=lambda channels: channels,
    )
    sw = AdapterSwitcher(_bank(tmp_path), model)
    predict = _batch_predictor(
        SimpleNamespace(),
        model,
        strategy,
        torch.device("cpu"),
        multi_stage=False,
        contrast_idx=None,
        rungs=RungServer(strategy, None),
        switcher=sw,
    )
    x = torch.randn(1, 6)

    def run(path, tesla):
        return predict(x, {"source_path": [path], "field_strength": torch.tensor([tesla])})

    y1, y3 = run("a.h5", 1.5), run("b.h5", 3.0)
    assert not torch.allclose(y1, y3, atol=1e-3)
    assert [Path(v["adapter"]).name for v in sw.summary()["volumes"].values()] == [
        "t15.pt",
        "t3.pt",
    ]
    with pytest.raises(AdapterMismatchError):
        run("c.h5", 0.55)


def test_swap_cost_and_drift_on_cpu(tmp_path):
    import time

    model = tiny_model(0)
    sw = AdapterSwitcher(_bank(tmp_path), model)
    base = {k: v.clone() for k, v in model.state_dict().items()}
    sw.activate("v0", {"field_strength": torch.tensor([1.5])})
    for i in range(200):
        sw.activate(f"v{i + 1}", {"field_strength": torch.tensor([3.0 if i % 2 == 0 else 1.5])})
    sw.activate("last", {"field_strength": torch.tensor([1.5])})
    # 200 unmerge/merge pairs: the base weights drift by float rounding only.
    drift = 0.0
    for name, layer in sw._layers.items():
        layer.unmerge()
        drift = max(drift, (layer.weight - base[f"{name}.weight"]).abs().max().item())
        layer.merge_weights()
    assert drift < 1e-5
    start = time.perf_counter()
    for i in range(200):
        sw.activate(f"w{i}", {"field_strength": torch.tensor([3.0 if i % 2 else 1.5])})
    assert (time.perf_counter() - start) / 200 < 0.05
