from pathlib import Path

import pytest

from spectramr.cli import app, bundle_cli


def test_the_parser_knows_the_three_verbs():
    parser = app.build_parser()
    for argv, func in (
        (["bundle", "pack", "c", "--card", "a", "--out", "o"], bundle_cli.run_pack),
        (["bundle", "verify", "b"], bundle_cli.run_verify),
        (["bundle", "infer", "b", "-i", "x", "-o", "y"], bundle_cli.run_infer),
    ):
        assert parser.parse_args(argv).func is func


def test_output_inside_the_bundle_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr("spectramr.application.model_bundle.verify_bundle", lambda folder: None)
    args = app.build_parser().parse_args(
        ["bundle", "infer", str(tmp_path), "-i", "x", "-o", str(Path(tmp_path) / "pred")]
    )
    with pytest.raises(ValueError, match="checksums"):
        args.func(args)


def test_infer_passes_absolute_paths(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("spectramr.application.model_bundle.verify_bundle", lambda folder: None)
    monkeypatch.setattr(app, "main", lambda argv: seen.extend(argv) or 0)
    monkeypatch.chdir(tmp_path)
    args = app.build_parser().parse_args(["bundle", "infer", "b", "-i", "x.nii", "-o", "pred"])
    assert args.func(args) == 0
    assert str(tmp_path / "x.nii") in seen
    assert str(tmp_path / "pred") in seen
