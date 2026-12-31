"""Unit tests for GeoMambaULFStrategy wiring (2026-06 Tier-1 fixes).

Covers two inert-mechanism (#16/#15) repairs:

* The metric-SFC SSOT block (``config.training.geomamba_ulf.metric_sfc``) is
  bridged onto the generator. The generator is built from ``config.model`` and
  never sees the ``geomamba_ulf`` training block, so without the bridge the
  whole ``MetricSFCConfig`` (beta / smoothing_sigma / connectivity / cache_dir)
  was inert — ``abl_no_metric_sfc`` (beta=0) was byte-identical to ``v0`` and
  the beta-HPO sweep was six identical runs.
* ``_extract_contrast_id`` reads ``contrast_idx`` in addition to
  ``contrast_id``. The loaders (m4raw / slice_dataset) and the default
  collation emit ``contrast_idx``; reading only ``contrast_id`` silently
  dropped it, collapsing FiLM conditioning to the same (gamma, beta) for every
  contrast.

The full ``__init__`` builds a DI container + AMP + an optimizer, so the
device-agnostic helpers are exercised on a bare ``__new__`` instance.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")
pytest.importorskip("scipy")

from spectramr.core.metrics.computer import create_validation_metrics_computer  # noqa: E402
from spectramr.core.volume_layout import to_depth_second  # noqa: E402
from spectramr.domain.exceptions import ConfigurationError  # noqa: E402
from spectramr.infrastructure.training.loop_state import LoopState  # noqa: E402
from spectramr.infrastructure.training.strategies.geomamba_ulf_strategy import (  # noqa: E402
    GeoMambaULFStrategy,
)
from spectramr.models.generators.geo_mamba_unet import GeoMambaUNet  # noqa: E402
from tests.utils.weight_table_stub import weight_table  # noqa: E402


def _tiny_model() -> GeoMambaUNet:
    return GeoMambaUNet(in_channels=1, out_channels=1, d_model=8, num_blocks=1)


# ---------------------------------------------------------------------------
# 1.4 — contrast_idx is read (FiLM conditioning fires)
# ---------------------------------------------------------------------------


def test_extract_contrast_id_reads_contrast_idx() -> None:
    """The standard ``contrast_idx`` key (m4raw / slice_dataset / collation)
    must be honoured, not silently dropped."""
    cid = GeoMambaULFStrategy._extract_contrast_id(
        {"contrast_idx": torch.tensor([2, 1])}, torch.zeros(2, 1, 4, 4)
    )
    assert cid is not None
    assert cid.tolist() == [2, 1]
    assert cid.dtype == torch.long


def test_extract_contrast_id_prefers_contrast_id_over_idx() -> None:
    """When both keys are present ``contrast_id`` wins (mrixfields convention)."""
    cid = GeoMambaULFStrategy._extract_contrast_id(
        {"contrast_id": torch.tensor([0]), "contrast_idx": torch.tensor([3])},
        torch.zeros(1, 1, 4, 4),
    )
    assert cid.tolist() == [0]


def test_extract_contrast_id_none_when_absent() -> None:
    cid = GeoMambaULFStrategy._extract_contrast_id({}, torch.zeros(1))
    assert cid is None


# ---------------------------------------------------------------------------
# 1.5 — metric_sfc SSOT is bridged onto the generator
# ---------------------------------------------------------------------------


def test_apply_metric_sfc_config_bridges_onto_model() -> None:
    """``geo_cfg.metric_sfc`` values land on the generator before any forward."""
    model = _tiny_model()
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s.env = SimpleNamespace(generator=model)
    geo_cfg = SimpleNamespace(
        metric_sfc=SimpleNamespace(
            beta=0.0, smoothing_sigma=3.0, connectivity=18, cache_dir="cache/x"
        )
    )
    s._apply_metric_sfc_config(geo_cfg)
    assert model.sfc_beta == 0.0
    assert model.sfc_smoothing_sigma == 3.0
    assert model.sfc_connectivity == 18
    assert model.sfc_cache_dir == "cache/x"


def test_apply_metric_sfc_config_noop_without_block() -> None:
    """No ``metric_sfc`` block → the model keeps its construction defaults."""
    model = _tiny_model()
    before = (model.sfc_beta, model.sfc_smoothing_sigma, model.sfc_connectivity)
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s.env = SimpleNamespace(generator=model)
    s._apply_metric_sfc_config(SimpleNamespace())  # geo_cfg has no metric_sfc
    s._apply_metric_sfc_config(None)  # geo_cfg absent entirely
    assert (model.sfc_beta, model.sfc_smoothing_sigma, model.sfc_connectivity) == before


def test_apply_metric_sfc_config_unwraps_ddp_module() -> None:
    """A DDP/EMA-wrapped generator (``.module``) is unwrapped before patching."""
    model = _tiny_model()
    wrapper = SimpleNamespace(module=model)
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s.env = SimpleNamespace(generator=wrapper)
    s._apply_metric_sfc_config(SimpleNamespace(metric_sfc=SimpleNamespace(beta=7.0)))
    assert model.sfc_beta == 7.0


# ---------------------------------------------------------------------------
# Commit 1 — PH loss is fail-loud when the [topology] extra is missing
# ---------------------------------------------------------------------------


def test_get_ph_loss_raises_when_topology_deps_missing(monkeypatch) -> None:
    """A non-zero cubical_ph_w2 weight with gudhi/POT absent must RAISE, not
    warn-and-skip. Skipping silently degrades the PH arm to plain L1 while it
    smoke-PASSes (pitfalls #9/#16). The strategy's whole method claim is PH."""
    from spectramr.models.losses.registry import LossRegistry

    class _NoDeps:
        def __init__(self, *a, **k):
            raise ImportError("gudhi/POT not installed")

    monkeypatch.setitem(LossRegistry._custom_losses, "cubical_ph_w2", _NoDeps)

    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s._ph_loss = None
    s._topology_cfg = None
    with pytest.raises(RuntimeError, match="topology"):
        s._get_ph_loss()


def test_get_ph_loss_caches_constructed_module(monkeypatch) -> None:
    """When deps are present the module is built once and cached."""
    from spectramr.models.losses.registry import LossRegistry

    calls = {"n": 0}

    class _FakePH:
        def __init__(self, *a, **k):
            calls["n"] += 1
            self.homology_dims = tuple(k.get("homology_dims", (0, 1)))
            self.wasserstein_p = k.get("wasserstein_p", 2)
            self.stratify_subvolumes = k.get("stratify_subvolumes", 1)

    monkeypatch.setitem(LossRegistry._custom_losses, "cubical_ph_w2", _FakePH)

    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s._ph_loss = None
    s._topology_cfg = None
    first = s._get_ph_loss()
    second = s._get_ph_loss()
    assert first is second
    assert calls["n"] == 1


# ---------------------------------------------------------------------------
# Cohort review 2026-09-03 — one weight owner, a truthful Beltrami, declared
# loss ownership
# ---------------------------------------------------------------------------


def _weights_cfg(entries, reconstruction=None):
    """A config double: ``image_losses`` entries and an optional lambda section."""
    return SimpleNamespace(
        losses=SimpleNamespace(
            image_losses=[{"name": n, "weight": w} for n, w in entries],
            kspace_losses=[],
            complex_losses=[],
            reconstruction=reconstruction if reconstruction is not None else SimpleNamespace(),
        ),
        training=SimpleNamespace(geomamba_ulf=None),
    )


def _bare_for_setup(cfg):
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s.config = cfg
    s.env = SimpleNamespace(generator=_tiny_model())
    s._apply_metric_sfc_config = lambda *_a, **_k: None
    s._ulf_unwarp = None
    s.logging_service = None
    return s


def test_the_three_weights_come_from_the_loss_weight_table() -> None:
    """``losses.image_losses`` entries are the one owner: the strategy used to read l1
    from ``losses.reconstruction.lambda_l1`` (schema default 10.0) and the topology
    terms through its own resolver."""
    s = _bare_for_setup(_weights_cfg([("l1", 10.0), ("cubical_ph_w2", 0.1)]))
    GeoMambaULFStrategy._setup_strategy_specific_components(s)
    s.loop_state = LoopState(iteration=1_000_000)
    assert (
        s._lambda_l1,
        s._optional_live_weight("cubical_ph_w2"),
        s._optional_live_weight("beltrami_diagnostic"),
    ) == (10.0, 0.1, 0.0)
    # The optional term is skipped by an explicit declaration check, not by the reader.
    with pytest.raises(ConfigurationError, match="must be written"):
        s._live_loss_weight("beltrami_diagnostic")
    # A schedule on the undeclared term still turns it on.
    s.loop_state = LoopState(iteration=0, loss_weight_overrides={"beltrami_diagnostic": 0.3})
    assert s._optional_live_weight("beltrami_diagnostic") == 0.3


def test_an_author_written_lambda_is_the_same_owner() -> None:
    """The table reads both surfaces; ``losses.reconstruction.lambda_l1`` written by
    the author resolves the same way an ``image_losses`` entry does."""
    s = _bare_for_setup(_weights_cfg([], reconstruction=SimpleNamespace(lambda_l1=3.0)))
    GeoMambaULFStrategy._setup_strategy_specific_components(s)
    s.loop_state = LoopState(iteration=1_000_000)
    assert (
        s._lambda_l1,
        s._optional_live_weight("cubical_ph_w2"),
        s._optional_live_weight("beltrami_diagnostic"),
    ) == (3.0, 0.0, 0.0)


def test_an_arm_without_an_l1_entry_is_refused() -> None:
    s = _bare_for_setup(_weights_cfg([("cubical_ph_w2", 1.0)]))
    with pytest.raises(ValueError, match=r"losses\.image_losses"):
        GeoMambaULFStrategy._setup_strategy_specific_components(s)


def test_a_weighted_beltrami_on_a_one_channel_output_raises() -> None:
    """Planted violation: 13 arms declared the term at out_channels=1 and it never
    computed (the silent skip this replaces)."""
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s.env = SimpleNamespace(generator=lambda x, mask=None, contrast_id=None: x)
    s._ulf_unwarp = None
    s._uncertainty_loss = None
    s.loop_state = LoopState(iteration=1_000_000)
    s._loss_weight_table = weight_table({"l1": 10.0, "beltrami_diagnostic": 0.05})
    s._topology_warmup_epochs = 0
    s._ph_loss = None
    s._beltrami_loss = None
    x = torch.rand(1, 1, 8, 8, 2)
    with pytest.raises(ValueError, match="displacement_head"):
        GeoMambaULFStrategy._compute_losses_impl(s, x, x, epoch=0)


def test_an_unweighted_beltrami_on_a_one_channel_output_is_simply_absent() -> None:
    """Weight 0 is an absent term, not an error, so every arm that deleted the entry
    trains on a 1-channel head."""
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s.env = SimpleNamespace(generator=lambda x, mask=None, contrast_id=None: x)
    s._ulf_unwarp = None
    s._uncertainty_loss = None
    s.loop_state = LoopState(iteration=1_000_000)
    s._loss_weight_table = weight_table({"l1": 10.0})
    s._topology_warmup_epochs = 0
    s._ph_loss = None
    s._beltrami_loss = None
    x = torch.rand(1, 1, 8, 8, 2)
    losses = GeoMambaULFStrategy._compute_losses_impl(s, x, x, epoch=0)
    assert set(losses) == {"loss_l1", "g_total_loss"}


def test_loss_ownership_is_declared() -> None:
    """The class states what it computes inline and that it folds nothing; the private
    weight resolver that made the same YAML weigh differently here is gone."""
    assert GeoMambaULFStrategy.inline_losses == frozenset(
        {"l1", "cubical_ph_w2", "beltrami_diagnostic", "masked_uncertainty_multi_contrast"}
    )
    assert GeoMambaULFStrategy.folds_image_losses is False
    assert not hasattr(GeoMambaULFStrategy, "_read_loss_weight")
    assert not hasattr(GeoMambaULFStrategy, "_search_loss_weight")


def _schema_block(**metric_sfc):
    from spectramr.config.schemas.training.geomamba_ulf import (
        GeoMambaULFTrainingConfigSchema,
    )

    return GeoMambaULFTrainingConfigSchema(**({"metric_sfc": metric_sfc} if metric_sfc else {}))


def test_a_declared_metric_sfc_on_a_model_without_one_raises() -> None:
    """#1752: the block was accepted and silently dropped when the generator has
    no ``sfc_beta``; an arm that writes it must be told nothing applies it."""
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s.env = SimpleNamespace(generator=torch.nn.Conv2d(1, 1, 1))
    with pytest.raises(ValueError, match="no metric space-filling curve"):
        s._apply_metric_sfc_config(_schema_block(beta=0.5))


def test_the_default_filled_block_on_a_model_without_one_stays_silent() -> None:
    """The schema fills ``metric_sfc`` by default, so an arm that never wrote it
    must keep training on a model without a metric SFC."""
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s.env = SimpleNamespace(generator=torch.nn.Conv2d(1, 1, 1))
    s._apply_metric_sfc_config(_schema_block())


def test_get_ph_loss_builds_from_topology_config(monkeypatch) -> None:
    """The declared topology knobs reach the loss, and the applied values are stamped."""
    from spectramr.config.schemas.training.geomamba_ulf import TopologyConfig
    from spectramr.models.losses.registry import LossRegistry

    seen: dict[str, Any] = {}

    class _RecordingPH:
        def __init__(self, homology_dims, wasserstein_p, stratify_subvolumes):
            seen.update(
                homology_dims=homology_dims,
                wasserstein_p=wasserstein_p,
                stratify_subvolumes=stratify_subvolumes,
            )
            self.homology_dims = tuple(homology_dims)
            self.wasserstein_p = wasserstein_p
            self.stratify_subvolumes = stratify_subvolumes

    monkeypatch.setitem(LossRegistry._custom_losses, "cubical_ph_w2", _RecordingPH)
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s._ph_loss = None
    s._topology_cfg = TopologyConfig(ph_dimensions=[0], wasserstein_p=1)
    s._get_ph_loss()
    assert seen == {"homology_dims": (0,), "wasserstein_p": 1, "stratify_subvolumes": 1}
    stamped = s._topology_provenance["cubical_ph_w2"]
    assert stamped["declared"]["wasserstein_p"] == 1
    assert stamped["applied"]["homology_dims"] == [0]


# ---------------------------------------------------------------------------
# Physical unwarp: one helper for training and validation
# ---------------------------------------------------------------------------


def _unwarp_geo_cfg(declared: bool, **unwarp_kw):
    from spectramr.config.schemas.training.geomamba_ulf import UnwarpConfig

    unwarp_kw.setdefault("enable_grad_nonlinearity", False)
    # An active EPI block must carry its shift parameter since ddcb9ab14.
    unwarp_kw.setdefault("echo_spacing_s", 5e-4)
    unwarp = UnwarpConfig(**unwarp_kw)
    fields = {"unwarp"} if declared else set()
    return SimpleNamespace(unwarp=unwarp, model_fields_set=fields)


def test_undeclared_unwarp_block_builds_no_unwarp() -> None:
    assert GeoMambaULFStrategy._build_ulf_unwarp(_unwarp_geo_cfg(False)) is None


def test_declared_unwarp_block_with_b0_and_no_map_raises() -> None:
    cfg = _unwarp_geo_cfg(True, enable_b0=True, enable_maxwell=False)
    with pytest.raises(ValueError, match="b0_map_key"):
        GeoMambaULFStrategy._build_ulf_unwarp(cfg)


def test_prepare_input_is_the_same_transform_on_every_call() -> None:
    """Train and validation both call _prepare_input, so one batch maps to one input."""
    cfg = _unwarp_geo_cfg(
        True,
        enable_b0=False,
        enable_maxwell=True,
        echo_spacing_s=5.5e-4,
        gradient_amplitudes_mt_per_m=[20.0, 20.0, 20.0],
        field_strength_t=0.064,
    )
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s._ulf_unwarp = GeoMambaULFStrategy._build_ulf_unwarp(cfg)
    x = torch.linspace(0.0, 1.0, 4 * 8 * 8).reshape(1, 1, 8, 8, 4)
    first = s._prepare_input(x, {})
    second = s._prepare_input(x, {})
    assert torch.equal(first, second)
    assert not torch.allclose(first, to_depth_second(x))


def test_prepare_input_is_the_depth_second_view_without_unwarp() -> None:
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s._ulf_unwarp = None
    x = torch.rand(1, 1, 5, 7, 3)  # loader layout: H=5, W=7, D=3, all distinct
    prepared = s._prepare_input(x, {})
    assert prepared.shape == (1, 1, 3, 5, 7)
    assert torch.equal(prepared, to_depth_second(x))


class _ShapeProbeGenerator(torch.nn.Module):
    """Records the shape the model is handed and returns it doubled, in the model's layout."""

    def __init__(self) -> None:
        super().__init__()
        self.seen_shapes: list[tuple[int, ...]] = []
        self.seen_masks: list[torch.Tensor | None] = []

    def forward(self, x, mask=None, contrast_id=None):
        self.seen_shapes.append(tuple(x.shape))
        self.seen_masks.append(mask)
        return 2.0 * x


def test_run_generator_hands_the_model_depth_at_dim2() -> None:
    """Distinct H, W, D: the model sees D at dim 2 and returns the depth-second frame."""
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s._ulf_unwarp = None
    gen = _ShapeProbeGenerator()
    x = torch.arange(1 * 1 * 5 * 7 * 3, dtype=torch.float32).reshape(1, 1, 5, 7, 3)
    mask = torch.ones(1, 1, 5, 7, 3)
    out = s._run_generator(gen, x, {}, mask, None)
    assert gen.seen_shapes == [(1, 1, 3, 5, 7)]
    assert gen.seen_masks[0].shape == (1, 1, 3, 5, 7)
    assert torch.equal(out, 2.0 * to_depth_second(x))


def test_beltrami_sees_the_model_frame_and_the_raw_displacement(monkeypatch) -> None:
    """The displacement's (x, y, z) components are tied to the model grid, so it is not permuted."""
    seen = {}

    class _DispGen(torch.nn.Module):
        def forward(self, x, mask=None, contrast_id=None):
            self.last_displacement = torch.zeros(1, 3, 3, 5, 7)
            return x

    def _beltrami(pred, displacement=None):
        seen["pred"] = tuple(pred.shape)
        seen["disp"] = tuple(displacement.shape)
        return torch.zeros(())

    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s.env = SimpleNamespace(generator=_DispGen())
    s._ulf_unwarp = None
    s._uncertainty_loss = None
    s.loop_state = LoopState(iteration=1_000_000)
    s._loss_weight_table = weight_table({"l1": 10.0, "beltrami_diagnostic": 0.05})
    s._topology_warmup_epochs = 0
    s._ph_loss = None
    monkeypatch.setattr(GeoMambaULFStrategy, "_get_beltrami_loss", lambda self: _beltrami)
    x = torch.rand(1, 1, 5, 7, 3)
    GeoMambaULFStrategy._compute_losses_impl(s, x, x, epoch=0)
    assert seen == {"pred": (1, 1, 3, 5, 7), "disp": (1, 3, 3, 5, 7)}


def test_run_generator_on_the_tiny_real_model_is_depth_second() -> None:
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s._ulf_unwarp = None
    model = _tiny_model().eval()
    x = torch.rand(1, 1, 8, 8, 4)  # H=W=8, D=4: depth is the odd one out
    with torch.no_grad():
        out = s._run_generator(model, x, {}, None, None)
    assert out.shape == to_depth_second(x).shape


# ---------------------------------------------------------------------------
# Validation carries the batch's contrast and brain mask into the generator
# ---------------------------------------------------------------------------


class _RecordingGenerator(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict] = []

    def forward(self, x, mask=None, contrast_id=None):
        self.calls.append({"mask": mask, "contrast_id": contrast_id})
        return x


def _validation_strategy(monkeypatch, n_contrasts: int):
    gen = _RecordingGenerator()
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s.env = SimpleNamespace(generator=gen, device=torch.device("cpu"))
    s.device = torch.device("cpu")
    s._film_n_contrasts = n_contrasts
    s._ulf_unwarp = None
    s.config = SimpleNamespace(model=SimpleNamespace(model_domain="image", input_type="image"), adapters=None)
    stub = SimpleNamespace(get_metric_names=lambda: ["psnr"])
    monkeypatch.setattr(
        GeoMambaULFStrategy, "validation_metrics_computer", property(lambda _self: stub)
    )
    scored = []

    def _score(self, output, target):
        scored.append((output.shape, target.shape))
        return {"psnr": 1.0}

    monkeypatch.setattr(GeoMambaULFStrategy, "_score_validation_output", _score)
    return s, gen, scored


def test_validation_passes_the_batch_contrast_and_mask(monkeypatch) -> None:
    s, gen, scored = _validation_strategy(monkeypatch, n_contrasts=3)
    mask = torch.ones(1, 1, 4, 4, 2)
    metrics = s.validation_step(
        torch.zeros(1, 1, 4, 4, 2),
        torch.zeros(1, 1, 4, 4, 2),
        batch_data={"contrast_idx": torch.tensor([2]), "foreground_mask": mask},
    )
    assert metrics == {"psnr": 1.0}
    assert gen.calls[0]["contrast_id"].tolist() == [2]
    assert torch.equal(gen.calls[0]["mask"], to_depth_second(mask))
    assert len(scored) == 1


def test_validation_raises_without_a_contrast_key_when_film_is_multi_contrast(monkeypatch) -> None:
    s, gen, _ = _validation_strategy(monkeypatch, n_contrasts=3)
    with pytest.raises(ValueError, match="contrast_id/contrast_idx"):
        s.validation_step(torch.zeros(1, 1, 4, 4, 2), torch.zeros(1, 1, 4, 4, 2), batch_data={})
    assert gen.calls == []


def test_validation_without_film_needs_no_contrast_key(monkeypatch) -> None:
    s, gen, _ = _validation_strategy(monkeypatch, n_contrasts=1)
    s.validation_step(torch.zeros(1, 1, 4, 4, 2), torch.zeros(1, 1, 4, 4, 2))
    assert gen.calls[0]["contrast_id"] is None
    assert gen.calls[0]["mask"] is None


def test_validation_windows_a_volume_larger_than_the_training_patch(monkeypatch) -> None:
    s, gen, scored = _validation_strategy(monkeypatch, n_contrasts=3)
    s.config = SimpleNamespace(
        data=SimpleNamespace(
            sampling=SimpleNamespace(patch_size=[8, 8, 4]), loader=SimpleNamespace(batch_size=1)
        ),
        validation=None,
        model=None,
    )
    mask = torch.zeros(1, 1, 16, 16, 8)
    mask[:, :, :8] = 1.0
    s.validation_step(
        torch.rand(1, 1, 16, 16, 8),
        torch.zeros(1, 1, 16, 16, 8),
        batch_data={"contrast_idx": torch.tensor([2]), "foreground_mask": mask},
    )
    assert len(gen.calls) > 1
    assert all(c["mask"].shape[2:] == (4, 8, 8) for c in gen.calls)  # depth-second windows
    assert {float(c["mask"].mean()) for c in gen.calls} >= {0.0, 1.0}  # each window's own mask
    assert all(c["contrast_id"].tolist() == [2] for c in gen.calls)
    assert scored == [(torch.Size([1, 1, 16, 16, 8]), torch.Size([1, 1, 16, 16, 8]))]


def test_validation_feeds_the_unwarped_input(monkeypatch) -> None:
    s, _gen, _ = _validation_strategy(monkeypatch, n_contrasts=1)
    seen = []
    monkeypatch.setattr(
        GeoMambaULFStrategy, "_prepare_input", lambda self, x, b: seen.append(x) or x + 1.0
    )
    s.validation_step(torch.zeros(1, 1, 4, 4, 2), torch.zeros(1, 1, 4, 4, 2), batch_data={})
    assert len(seen) == 1


def test_an_undeclared_unwarp_block_defaults_to_every_term_off() -> None:
    """The schema default must construct: the all-on field defaults fail the shift check."""
    from spectramr.config.schemas.training.geomamba_ulf import GeoMambaULFTrainingConfigSchema

    unwarp = GeoMambaULFTrainingConfigSchema().unwarp
    assert not (unwarp.enable_b0 or unwarp.enable_grad_nonlinearity or unwarp.enable_maxwell)


def test_the_p3_arm_scores_topology_w2_through_validation(monkeypatch) -> None:
    """Reachability: the P3 arm's ``metrics.compute`` resolves the registered
    ``cubical_ph_w2_distance`` and the strategy's own ``validation_step`` reports it."""
    pytest.importorskip("gudhi")
    pytest.importorskip("ot")
    from pathlib import Path

    from spectramr.config.settings import TrainingSettings

    arm = (
        Path(__file__).resolve().parents[5]
        / "experiments/inprogress/geomamba_ulf/geomamba_ulf_v1_p3.yaml"
    )
    settings = TrainingSettings.from_yaml(str(arm))
    assert "cubical_ph_w2_distance" in settings.metrics.compute
    # LPIPS needs downloaded weights; the topology metric and one pixel metric suffice here.
    metrics_cfg = settings.metrics.model_copy(
        update={"compute": ["psnr", "cubical_ph_w2_distance"]}
    )
    s, gen, _ = _validation_strategy(monkeypatch, n_contrasts=3)
    monkeypatch.undo()  # keep the bare instance, restore the real computer and scorer
    s.config = settings.model_copy(update={"metrics": metrics_cfg})
    s._validation_computer = None
    gen.forward = lambda x, mask=None, contrast_id=None: x

    # A second blob in the prediction is a topological error (one extra H0 component).
    target = torch.zeros(1, 1, 16, 16, 2)
    target[:, :, 2:6, 2:6, :] = 1.0
    wrong = target.clone()
    wrong[:, :, 10:14, 10:14, :] = 1.0
    batch = {"contrast_idx": torch.tensor([0])}
    metrics = s.validation_step(wrong, target, batch_data=batch)
    key = next(k for k in metrics if k.endswith("cubical_ph_w2_distance"))
    assert metrics[key] > 0.0
    assert s.validation_step(target.clone(), target, batch_data=batch)[key] == pytest.approx(
        0.0, abs=1e-6
    )


def test_validation_scores_slices_like_the_baselines(monkeypatch) -> None:
    """PSNR is the mean over depth slices, not one value of the volume."""
    s, _gen, _ = _validation_strategy(monkeypatch, n_contrasts=1)
    monkeypatch.undo()  # keep the bare instance, restore the real computer and scorer
    s._validation_computer = create_validation_metrics_computer(["psnr", "mse"], data_range=1.0)
    monkeypatch.setattr(
        GeoMambaULFStrategy,
        "validation_metrics_computer",
        property(lambda self: self._validation_computer),
    )
    target = torch.zeros(1, 1, 16, 16, 2)
    pred = target.clone()
    pred[..., 0], pred[..., 1] = 0.1, 0.01  # 20 dB and 40 dB
    metrics = s.validation_step(pred, target, batch_data={})
    assert metrics["psnr"] == pytest.approx(30.0, abs=1e-3)
    assert metrics["mse"] == pytest.approx((0.01 + 0.0001) / 2)
    assert s._last_visual_pred.shape == s._last_visual_target.shape == (2, 1, 16, 16)


def _uncertainty_strategy(lr: float) -> tuple[GeoMambaULFStrategy, object]:
    import torch

    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s._uncertainty_loss = torch.nn.Linear(1, 1)
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=lr)
    s._register_uncertainty_group(opt)
    return s, opt


def test_uncertainty_group_uses_the_learning_rate_opt_g_uses() -> None:
    """Item 29: opt_g's own lr (multiplier / generator lr applied), not the base optimizer lr."""
    _, opt = _uncertainty_strategy(3e-5)
    assert opt.param_groups[-1]["lr"] == 3e-5


def test_resume_refuses_a_checkpoint_written_before_the_group_lr_fix() -> None:
    s, _ = _uncertainty_strategy(3e-5)
    state = s.strategy_state_dict()
    assert state["uncertainty_group_lr"] == 3e-5
    old = {k: v for k, v in state.items() if k != "uncertainty_group_lr"}
    with pytest.raises(RuntimeError, match="predates the uncertainty-group"):
        s.load_strategy_state_dict(old, load_optimizer=True)
    s.load_strategy_state_dict(old, load_optimizer=False)  # a fresh optimizer is not stale
    s.load_strategy_state_dict(state, load_optimizer=True)


def test_inference_feeds_depth_second_and_returns_the_loader_layout() -> None:
    """Inference gets the loader's depth-last batch; the model must read D at dim 2."""
    from spectramr.infrastructure.inference.geomamba_ulf_inference_strategy import (
        GeoMambaULFInferenceStrategy,
    )

    gen = _ShapeProbeGenerator()
    s = GeoMambaULFInferenceStrategy.__new__(GeoMambaULFInferenceStrategy)
    s.model = gen
    s.device = torch.device("cpu")
    s.config = {}
    x = torch.arange(1 * 1 * 5 * 7 * 3, dtype=torch.float32).reshape(1, 1, 5, 7, 3)
    out = s.run_inference(x, mask=torch.ones(1, 1, 5, 7, 3))
    assert gen.seen_shapes == [(1, 1, 3, 5, 7)]
    assert gen.seen_masks[0].shape == (1, 1, 3, 5, 7)
    assert torch.equal(out, 2.0 * x)


def _beltrami_for(entry_kwargs: dict) -> torch.nn.Module:
    from spectramr.config.schemas.loss import LossComponentConfig, LossConfigSchema

    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s._beltrami_loss = None
    s.device = torch.device("cpu")
    s.config = SimpleNamespace(
        losses=LossConfigSchema(
            policy={"output_domain": "image"},
            image_losses=[
                LossComponentConfig(name="beltrami_diagnostic", weight=0.05, kwargs=entry_kwargs)
            ]
        )
    )
    return GeoMambaULFStrategy._get_beltrami_loss(s)


def test_beltrami_entry_kwargs_reach_the_built_loss() -> None:
    assert "beltrami_diagnostic" in GeoMambaULFStrategy.routed_loss_kwargs
    assert _beltrami_for({}).reduction == "mean"
    built = _beltrami_for({"reduction": "infty", "eps": 1e-3})
    assert (built.reduction, built.eps) == ("infty", 1e-3)


def test_beltrami_unknown_entry_kwarg_raises() -> None:
    with pytest.raises(Exception, match="bogus"):
        _beltrami_for({"bogus": 1})


def _unc_losses(**kwargs):
    from spectramr.config.schemas.loss import LossComponentConfig, LossConfigSchema

    entry = LossComponentConfig(name="masked_uncertainty_multi_contrast", weight=10.0, kwargs=kwargs)
    return LossConfigSchema(policy={"output_domain": "image"}, image_losses=[entry])


def test_uncertainty_entry_kwargs_reach_the_built_loss() -> None:
    s = GeoMambaULFStrategy.__new__(GeoMambaULFStrategy)
    s.device = torch.device("cpu")
    s._film_n_contrasts = 3
    s.config = SimpleNamespace(losses=_unc_losses(init_log_sigma=0.5, eps=1e-3))
    built = s._build_uncertainty_loss()
    assert built.eps == 1e-3
    assert float(built.log_sigma[0].detach()) == 0.5
    assert built.log_sigma.numel() == 3
    s.config = SimpleNamespace(losses=_unc_losses(n_contrasts=9))
    with pytest.raises(Exception, match="n_contrasts"):
        s._build_uncertainty_loss()


def test_the_uncertainty_entry_is_the_switch_for_the_owned_module() -> None:
    from spectramr.infrastructure.distributed.owned_modules import OWNED_MODULE

    cfg = SimpleNamespace(losses=_unc_losses(), training=SimpleNamespace(geomamba_ulf=None))
    assert ("_uncertainty_loss", OWNED_MODULE) in GeoMambaULFStrategy.owned_module_declarations(cfg)
    off = SimpleNamespace(
        losses=_unc_losses().model_copy(update={"image_losses": []}),
        training=SimpleNamespace(geomamba_ulf=None),
    )
    assert all(n != "_uncertainty_loss" for n, _ in GeoMambaULFStrategy.owned_module_declarations(off))


def test_the_retired_uncertainty_block_is_refused() -> None:
    from spectramr.config.schemas.training.geomamba_ulf import GeoMambaULFTrainingConfigSchema

    with pytest.raises(Exception, match="uncertainty"):
        GeoMambaULFTrainingConfigSchema.model_validate({"uncertainty": {"enabled": True}})
