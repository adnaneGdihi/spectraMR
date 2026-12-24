"""Characterisation pins for the parts of ``evaluation_metrics`` the values golden misses.

Helpers, the range contract, the shape check, chunking, and the stateful feature metrics
(driven through injected fake backbones, so no weights are downloaded). Metrics are built
with ``__new__`` plus ``BaseMetric.__init__`` so no pin touches a module global that a
split moves; the one global patched (the chunk size) is patched in whichever module owns
``_image_chunks``. Every outcome, a raise included, is compared to a committed JSON.
"""

from __future__ import annotations

import logging
import sys

import pytest
import torch

from tests.fixtures.golden_io import GOLDEN_ROOT, REGEN_HINT, golden_json

PINS = GOLDEN_ROOT / "metrics" / "evaluation_metrics_pins.json"


def _em():
    import spectramr.core.metrics.evaluation_metrics as em

    return em


def _chunk_owner():
    """The module that defines ``_image_chunks`` (and so reads ``METRIC_CHUNK_IMAGES``)."""
    return sys.modules["spectramr.core.metrics.evaluation_metrics.base"]


def _gen() -> torch.Generator:
    return torch.Generator().manual_seed(7)


def _vals(x) -> list[float]:
    return torch.as_tensor(x).detach().double().flatten().tolist()


def _outcome(fn) -> dict:
    try:
        return {"value": _vals(fn())}
    except Exception as exc:  # the raise is the characterised behaviour
        return {"raises": type(exc).__name__, "message": str(exc)}


class _Feat(torch.nn.Module):
    """6 deterministic features from a 3-channel image."""

    def forward(self, x):
        return torch.cat([x.mean(dim=(2, 3)), x.std(dim=(2, 3))], dim=1)


class _Logits(torch.nn.Module):
    def forward(self, x):
        m = x.mean(dim=(2, 3))
        return torch.cat([m, -m, m * 2], dim=1)


class _MeanBackbone(torch.nn.Module):
    def forward(self, preds, target):
        return (preds - target).abs().mean(dim=(1, 2, 3))


class _Recorder:
    """Stands in for a torchmetrics state object: records what update() received."""

    device = torch.device("cpu")

    def __init__(self):
        self.real: list[float] = []
        self.fake: list[float] = []

    def update(self, x, real):
        (self.real if real else self.fake).append(float(x.double().sum()))

    def compute(self):
        return torch.tensor([sum(self.real), sum(self.fake), float(len(self.real))])


def _bare(cls, **attrs):
    obj = cls.__new__(cls)
    _em().BaseMetric.__init__(obj, "cpu")
    for k, v in attrs.items():
        setattr(obj, k, v)
    return obj


def _imgs(g, n=8, c=3, hw=12):
    return torch.rand(n, c, hw, hw, generator=g), torch.rand(n, c, hw, hw, generator=g)


def _chunked(monkeypatch, size=2):
    monkeypatch.setattr(_chunk_owner(), "METRIC_CHUNK_IMAGES", size)


def _cases(monkeypatch) -> dict[str, dict]:
    em = _em()
    from spectramr.core.metrics.channel_adapter import ChannelMode
    from spectramr.core.metrics.data_range_contract import QuantileScaleContract

    g = _gen()  # one stream: every tensor below is distinct
    p, t = _imgs(g)
    cases: dict = {}
    pos, signed, hot = (
        torch.rand(2, 1, 8, 8, generator=g),
        torch.rand(2, 1, 8, 8, generator=g) * 2 - 1,
        3.0 * torch.ones(1, 1, 4, 4),
    )
    contract = QuantileScaleContract(quantile=0.99, source="pin")
    cases["range_declared"] = _outcome(
        lambda: em.resolve_image_data_range(pos, 5.0, metric_name="m")
    )
    cases["range_unsigned"] = _outcome(
        lambda: em.resolve_image_data_range(pos, None, metric_name="m")
    )
    cases["range_signed"] = _outcome(
        lambda: em.resolve_image_data_range(signed, None, metric_name="m")
    )
    cases["range_over_tolerance"] = _outcome(
        lambda: em.resolve_image_data_range(hot, None, metric_name="m")
    )
    cases["range_contract"] = _outcome(
        lambda: em.resolve_image_data_range(pos, None, metric_name="m", contract=contract)
    )
    cases["range_contract_peak"] = _outcome(
        lambda: em.resolve_image_data_range(hot * 200, None, metric_name="m", contract=contract)
    )
    w = em.gaussian_kernel(7, 1.5, torch.device("cpu"))
    cases["gaussian_kernel"] = _outcome(lambda: w)
    a, b = torch.rand(2, 1, 16, 16, generator=g), torch.rand(2, 1, 16, 16, generator=g)
    cases["ssim_map"] = _outcome(lambda: em.compute_ssim_map(a, b, w, data_range=1.0))
    cases["ssim_map_bad_range"] = _outcome(lambda: em.compute_ssim_map(a, b, w, data_range=0.0))

    def under_autocast():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            return em.compute_ssim_map(a * 300, b * 300, w, data_range=300.0)

    cases["ssim_map_autocast"] = _outcome(under_autocast)
    cases["log_filter"] = _outcome(
        lambda: torch.cat([x.flatten() for x in em.apply_log_filter(a, b, 1.0)])
    )

    base = _bare(em.BaseMetric)
    cases["shape_equal"] = _outcome(lambda: base._check_shapes(a, a) or 0.0)
    cases["shape_mismatch"] = _outcome(lambda: base._check_shapes(a, b[:1]))
    free = _bare(em.BaseMetric)
    free.ALLOWS_UNEQUAL_SAMPLE_COUNT = True
    cases["shape_unequal_sample_ok"] = _outcome(lambda: free._check_shapes(a, b[:1]) or 0.0)
    cases["shape_unequal_trailing"] = _outcome(lambda: free._check_shapes(a, b[..., :8]))

    _chunked(monkeypatch, 2)
    cases["chunks"] = _outcome(lambda: [len(c[0]) for c in _chunk_owner()._image_chunks(p, t)])
    cases["to_tensor"] = _outcome(lambda: base._to_tensor([1.0, 2.0]))

    # Stateful accumulators through injected backbones.
    psnr = em.PSNR()
    cases["psnr_update_compute"] = _outcome(lambda: (psnr.update(a, b), psnr.compute())[1] or 0.0)
    cases["psnr_value"] = _outcome(lambda: psnr(a, b))

    inc = _bare(em.InceptionScoreMetric, generated_features=[], inception_model=_Logits())
    cases["is_update_compute"] = _outcome(lambda: (inc.update(p, t), inc.compute())[1])
    cases["is_empty"] = _outcome(
        lambda: _bare(em.InceptionScoreMetric, generated_features=[]).compute()
    )

    med = _bare(
        em.MedFID, model=_Feat(), _model_available=True, _extractor_error=None,
        pred_features=[], target_features=[], feature_dim=6,
    )  # fmt: skip
    cases["med_fid_update_compute"] = _outcome(lambda: (med.update(p, t), med.compute())[1])
    cases["med_fid_compute_metric"] = _outcome(lambda: med.compute_metric(p, t))
    cases["med_fid_one_image"] = _outcome(lambda: med.compute_metric(p[:1], t[:1]))
    gone = _bare(
        em.MedFID, _model_available=False, _extractor_error=OSError("offline"),
        pred_features=[], target_features=[],
    )  # fmt: skip
    cases["med_fid_no_weights"] = _outcome(lambda: gone.compute_metric(p, t))

    fid = _bare(
        em.FID,
        use_torchmetrics=True,
        fid=_Recorder(),
        channel_mode=ChannelMode("auto"),
        feature_layer=64,
    )
    cases["fid_update"] = _outcome(lambda: (fid.compute_metric(p, t), fid.compute())[1])
    kid = _bare(em.KID, kid=_Recorder(), channel_mode=ChannelMode("auto"), subset_size=2)
    cases["kid_update"] = _outcome(lambda: (kid.compute_metric(p, t), kid.compute())[1])
    lp = _bare(
        em.LPIPS, lpips=_MeanBackbone(), _backend="injected", channel_mode=ChannelMode("auto")
    )
    cases["lpips_chunked"] = _outcome(lambda: lp.compute_metric(p, t))
    cases["lpips_too_small"] = _outcome(lambda: lp.compute_metric(p[..., :4, :4], t[..., :4, :4]))
    cases["lpips_nonfinite"] = _outcome(lambda: lp.compute_metric(p * float("nan"), t))
    return cases


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


@pytest.fixture(scope="module")
def expected() -> dict:
    mp = pytest.MonkeyPatch()
    try:
        return golden_json(PINS, lambda: _cases(mp))
    finally:
        mp.undo()


def _same(got: dict, want: dict) -> bool:
    if got.keys() != want.keys():
        return False
    for k, w in want.items():
        g = got[k]
        if "raises" in w or "raises" in g:
            if g != w:
                return False
            continue
        try:
            torch.testing.assert_close(
                torch.tensor(g["value"]), torch.tensor(w["value"]), rtol=1e-5, atol=1e-6
            )
        except AssertionError:
            return False
    return True


def test_pins_match(monkeypatch, expected) -> None:
    got = _cases(monkeypatch)
    bad = sorted(k for k in expected if k not in got or not _same({k: got[k]}, {k: expected[k]}))
    assert not bad and got.keys() == expected.keys(), f"{bad}. {REGEN_HINT}"


def test_chunk_size_is_read_at_call_time(monkeypatch) -> None:
    x = torch.zeros(5, 1, 2, 2)
    assert [len(c[0]) for c in _chunk_owner()._image_chunks(x)] == [5]
    monkeypatch.setattr(_chunk_owner(), "METRIC_CHUNK_IMAGES", 2)
    assert [len(c[0]) for c in _chunk_owner()._image_chunks(x)] == [2, 2, 1]


# Rule 15: the comparison must be able to fail.


def test_planted_constant_change_turns_a_pin_red(monkeypatch, expected) -> None:
    em = _em()
    got = _cases(monkeypatch)
    assert _same({"ssim_map": got["ssim_map"]}, {"ssim_map": expected["ssim_map"]})
    orig = em.compute_ssim_map
    monkeypatch.setattr(em, "compute_ssim_map", lambda *a, **k: orig(*a, **{**k, "k1": 0.02}))
    moved = _cases(monkeypatch)
    assert not _same({"ssim_map": moved["ssim_map"]}, {"ssim_map": expected["ssim_map"]})


def test_planted_outcome_kind_change_turns_a_pin_red(expected) -> None:
    flipped = dict(expected["range_over_tolerance"], raises="ValueError")
    assert not _same({"x": expected["range_over_tolerance"]}, {"x": flipped})


# Rule 15 for the two source scans that a package split would otherwise blind.


def _package(tmp_path, files: dict[str, str]):
    root = tmp_path / "evaluation_metrics"
    root.mkdir()
    for name, text in files.items():
        (root / name).write_text(text)
    return root


def test_environ_scan_flags_a_write_in_a_non_init_submodule(tmp_path) -> None:
    from tests.fixtures.package_scan import module_level_environ_writes

    clean = _package(tmp_path, {"__init__.py": "X = 1\n", "psnr.py": "def f():\n    pass\n"})
    assert module_level_environ_writes(clean) == []
    dirty = tmp_path / "dirty"
    dirty.mkdir()
    (dirty / "__init__.py").write_text("X = 1\n")
    (dirty / "psnr.py").write_text("import os\nos.environ['A'] = '1'\n")
    (dirty / "kid.py").write_text("import os\nos.environ.setdefault('B', '1')\n")
    assert len(module_level_environ_writes(dirty)) == 2


def test_environ_scan_ignores_a_write_inside_a_function(tmp_path) -> None:
    from tests.fixtures.package_scan import module_level_environ_writes

    ok = _package(tmp_path, {"__init__.py": "import os\ndef f():\n    os.environ['A'] = '1'\n"})
    assert module_level_environ_writes(ok) == []


_TV_TRY = "try:\n    import torchvision\nexcept ImportError:\n    torchvision = None\n"


def test_torchvision_try_is_located_in_a_submodule(tmp_path) -> None:
    from tests.fixtures.package_scan import torchvision_try_owners

    root = _package(tmp_path, {"__init__.py": "X = 1\n", "torchvision_backbone.py": _TV_TRY})
    owners = torchvision_try_owners(root)
    assert [f.name for f, _ in owners] == ["torchvision_backbone.py"]


def test_two_torchvision_tries_are_both_reported(tmp_path) -> None:
    from tests.fixtures.package_scan import torchvision_try_owners

    root = _package(tmp_path, {"__init__.py": _TV_TRY, "med_fid.py": _TV_TRY})
    assert len(torchvision_try_owners(root)) == 2


def test_a_single_module_file_is_scanned_too(tmp_path) -> None:
    from tests.fixtures.package_scan import torchvision_try_owners

    (tmp_path / "evaluation_metrics.py").write_text(_TV_TRY)
    assert len(torchvision_try_owners(tmp_path / "evaluation_metrics")) == 1
