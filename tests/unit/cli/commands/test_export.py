"""``spectramr export`` accepts the checkpoint path as ``str`` as well as ``Path``."""

from __future__ import annotations

import argparse

import pytest

from spectramr.cli.commands import export as export_cmd


@pytest.mark.parametrize("as_type", [str, export_cmd.Path])
def test_a_str_or_path_model_reaches_settings_resolution(monkeypatch, as_type):
    """The argparse parser hands over a Path, but `export` is public API and callers
    pass strings; the clobber check used to raise AttributeError on `str.parent`."""
    import spectramr.infrastructure.validation.inference_settings as inf

    reached = []

    def resolve(config, ckpt, **kw):
        reached.append(ckpt)
        raise RuntimeError("stop")

    monkeypatch.setattr(inf, "resolve_inference_settings", resolve)
    args = argparse.Namespace(model=as_type("/x/best.pt"), config="/x/arm.yaml", format="onnx")
    assert export_cmd.export(args) == 1
    assert reached == [as_type("/x/best.pt")]


def test_the_clobber_guard_still_refuses_an_output_named_like_the_input(tmp_path):
    with pytest.raises(ValueError, match="overwrite the input"):
        export_cmd.export_output_paths(tmp_path / "best.onnx", "onnx")
