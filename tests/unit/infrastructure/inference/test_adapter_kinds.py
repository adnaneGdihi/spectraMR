"""SPEC-LIFECYCLE-001 F11: the adapter-kind registry, the LoRA kind and the adapter file."""

import pytest
import torch

from spectramr.config.schemas.adapter_bank import AdapterKey
from spectramr.infrastructure.inference.adapter_kinds import (
    ADAPTER_KINDS,
    adapter_kind,
    key_of,
    read_adapter,
    register_adapter_kind,
)
from spectramr.models.lora import LoRALinear
from tests.fixtures.adapter_bank_files import tiny_model, write_bank_adapter

pytestmark = pytest.mark.unit


def test_lora_is_registered_and_an_unknown_kind_raises_naming_the_registered():
    assert "lora" in ADAPTER_KINDS
    with pytest.raises(ValueError, match=r"registered: \['lora'\]"):
        adapter_kind("prefix")


def test_a_duplicate_kind_name_raises():
    with pytest.raises(ValueError, match="already registered"):
        register_adapter_kind("lora")(type("X", (), {}))


def test_the_file_round_trips_the_key_and_the_lora_tensors(tmp_path):
    key = AdapterKey(field_strength_t=3.0, vendor="siemens")
    path = write_bank_adapter(tmp_path / "a.pt", key, seed=1)
    assert key_of(path) == key
    tensors, spec = read_adapter(path)
    assert sorted(tensors) == ["0.lora_A", "0.lora_B", "2.lora_A", "2.lora_B"]
    assert spec == {"kind": "lora", "lora_alpha": 4}


def test_a_file_with_no_adapter_key_raises_naming_it(tmp_path):
    from spectramr.infrastructure.checkpointing import codecs
    from tests.fixtures.run_state_files import write_run_state

    path = write_run_state(tmp_path / "plain.pt", {"generator": {"w": torch.zeros(1)}})
    with pytest.raises(ValueError, match=r"plain\.pt.*no manifest\.lifecycle\.adapter_key"):
        key_of(path)
    with pytest.raises(ValueError, match=r"plain\.pt is not an adapter file"):
        read_adapter(path)
    assert codecs.read(path)["models"]


def test_attach_injects_into_a_bare_model_and_refuses_other_targets(tmp_path):
    path = write_bank_adapter(tmp_path / "a.pt", AdapterKey(field_strength_t=3.0), seed=1)
    tensors, spec = read_adapter(path)
    kind = adapter_kind("lora")
    bare = tiny_model(0)
    layers = kind.attach(bare, tensors, spec)
    assert sorted(layers) == ["0", "2"] and isinstance(bare[0], LoRALinear)
    with pytest.raises(ValueError, match="adapter targets"):
        kind.attach(tiny_model(0)[:1], {"2.lora_A": tensors["0.lora_A"]}, spec)


def test_swap_changes_the_output_and_swapping_back_restores_it(tmp_path):
    a = read_adapter(write_bank_adapter(tmp_path / "a.pt", AdapterKey(field_strength_t=1.5), 1))
    b = read_adapter(write_bank_adapter(tmp_path / "b.pt", AdapterKey(field_strength_t=3.0), 2))
    kind = adapter_kind("lora")
    model = tiny_model(0)
    layers = kind.attach(model, *a)
    x = torch.randn(3, 6)
    kind.swap(layers, a[0])
    ya = model(x)
    kind.swap(layers, b[0])
    yb = model(x)
    kind.swap(layers, a[0])
    assert not torch.allclose(ya, yb, atol=1e-3)
    assert torch.allclose(model(x), ya, atol=1e-5)
