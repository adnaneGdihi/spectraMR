"""Unit tests for GuidedSuperResolutionStrategy reference extraction and input building."""

import pytest
import torch

from spectramr.models.losses.computers.base import LossOutput
from tests.utils.weight_table_stub import weighted_computer


def _strategy(slab: int = 3):
    from spectramr.infrastructure.training.strategies.guided_sr_strategy import (
        GuidedSuperResolutionStrategy,
    )

    st = object.__new__(GuidedSuperResolutionStrategy)
    st._ref_slab_size = slab
    return st


@pytest.mark.parametrize(
    ("mode", "size", "first"),
    [("center_slice", 1, 4), ("center_slab", 3, 3), ("random_slice", 1, None), ("random_slab", 3, None)],
)
def test_the_reference_is_slices_of_the_depth_axis(mode, size, first):
    volume = torch.randn(2, 1, 16, 12, 8)  # [B, C, H, W, D], D != H != W
    ref, start = _strategy()._extract_reference(volume, mode=mode)
    assert torch.equal(ref, volume[..., start : start + size])
    assert 0 <= start <= 8 - size
    assert first is None or start == first


def test_a_2d_batch_is_refused_rather_than_referenced_with_the_target():
    with pytest.raises(ValueError, match="the target itself"):
        _strategy()._extract_reference(torch.randn(2, 1, 64, 64), mode="random_slab")


@pytest.mark.parametrize(("mode", "depth"), [("random_slab", 3), ("center_slice", 1)])
def test_a_reference_as_deep_as_the_volume_is_refused(mode, depth):
    with pytest.raises(ValueError, match="whole target"):
        _strategy()._extract_reference(torch.randn(1, 1, 8, 8, depth), mode=mode)


def test_an_unknown_reference_mode_raises():
    with pytest.raises(ValueError, match="Unknown reference mode"):
        _strategy()._extract_reference(torch.randn(1, 1, 8, 8, 4), mode="invalid")


def test_the_reference_is_placed_where_it_was_taken_from():
    ulf = torch.zeros(1, 1, 8, 8, 6)
    ref = torch.full((1, 1, 8, 8, 2), 42.0)
    padded = _strategy()._build_reference_input(ulf, ref, start=4)[:, 1:]
    assert torch.equal(padded[..., 4:6], ref)
    assert torch.count_nonzero(padded[..., :4]) == 0


def _guided_sr_step(discriminator=None, scale=float("nan")):
    """GuidedSR's real step closures; the reconstruction term is ``scale`` times the mean."""
    import types

    from spectramr.infrastructure.training.strategies.guided_sr_strategy import (
        GuidedSuperResolutionStrategy,
    )
    from spectramr.models.losses.computers.base import LossOutput

    class _Gen(torch.nn.Conv3d):
        def forward(self, input, style_source=None, pool_style_over_depth=False):
            return super().forward(input)

    gen = _Gen(2, 1, 3, padding=1)
    st = object.__new__(GuidedSuperResolutionStrategy)
    st.loop_state = types.SimpleNamespace(iteration=0, epoch=0)
    st.device = torch.device("cpu")
    st.env = types.SimpleNamespace(
        generator=gen, losses={}, discriminator=discriminator, opt_g=torch.optim.SGD(gen.parameters(), 0.1)
    )
    if discriminator is not None:
        vars(st.env)["opt_d"] = torch.optim.SGD(discriminator.parameters(), 0.1)
        st._lambda_adv, st._bce_loss = 1.0, torch.nn.BCEWithLogitsLoss()
    st._ref_mode, st._ref_slab_size = "center_slice", 1
    st._lambda_recon = 1.0
    st._lambda_content_preservation = 0.0
    st._lambda_ref_consistency = 0.0
    l1 = torch.nn.L1Loss()
    st._ssim_loss = st._hfen_loss = st._content_criterion = st._ref_criterion = l1

    def _recon(pred, target, **_):
        return LossOutput(total=pred.mean() * scale, components={}, metrics={})

    st.loss_computer = weighted_computer(ssim=2.0, hfen=2.0)
    st.loss_computer.compute, st.config = _recon, None
    x = torch.rand(1, 1, 16, 16, 3)
    return st.train_step({"input": x, "target": x.clone()}, epoch=0), gen


def test_a_non_finite_generator_loss_reaches_the_executor_guard_and_raises():
    """#1471: the executor's pre-backward guard owns the non-finite rule. Without a
    GradScaler it must raise on GuidedSR's real closure before any weight moves."""
    from unittest.mock import MagicMock

    from spectramr.infrastructure.training.optimizers.amp_policy import AMPPolicy
    from spectramr.infrastructure.training.step_executor import StepExecutor

    steps, gen = _guided_sr_step()
    before = [p.detach().clone() for p in gen.parameters()]
    helper = MagicMock(device_type="cpu", enabled=False, scaler=None)
    executor = StepExecutor(amp_helper=helper, amp_policy=AMPPolicy())
    with pytest.raises(RuntimeError, match="Non-finite loss"):
        executor.execute_step(steps, epoch=0, global_step=0)
    for p, b in zip(gen.parameters(), before, strict=True):
        assert torch.equal(p.detach(), b)


def test_the_closure_returns_the_non_finite_loss_instead_of_raising_itself():
    """Under AMP the scaler, not the closure, decides; so the closure hands the
    real value back and never raises on it."""
    steps, _ = _guided_sr_step()
    loss = steps[0]["closure"]()
    assert not torch.isfinite(loss)
    assert loss.grad_fn is not None


def test_the_generator_step_leaves_no_gradient_in_the_critic():
    """Accumulated generator gradients must not reach the critic's update."""
    disc = torch.nn.Conv2d(1, 1, 3, padding=1)
    steps, gen = _guided_sr_step(disc, scale=1.0)
    steps[0]["closure"]().backward()
    assert gen.weight.grad is not None and disc.weight.grad is None
    steps[1]["closure"]().backward()
    assert disc.weight.grad is not None


def _val_strategy(generator, ref_mode="random_slab", slab=3, iteration=0, seen=None):
    """A strategy with the fields validation reads; the loss is the MSE of what it is handed."""
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.guided_sr_strategy import (
        GuidedSuperResolutionStrategy,
    )
    from tests.unit.pipelines.test_validation_fail_loud import _logging_cfg

    strategy = object.__new__(GuidedSuperResolutionStrategy)
    strategy.loop_state = SimpleNamespace(iteration=iteration, epoch=0)
    strategy.env = SimpleNamespace(generator=generator, losses={})
    record = {} if seen is None else seen

    def _compute(**kwargs):
        record.update(kwargs)
        return LossOutput(total=(kwargs["pred"] - kwargs["target"]).pow(2).mean(), components={})

    strategy.loss_computer = SimpleNamespace(compute=_compute)
    strategy._ref_slab_size, strategy._ref_mode = slab, ref_mode
    strategy._val_slice_chunk = None
    strategy.device = torch.device("cpu")
    vars(strategy)["config"] = SimpleNamespace(logging=_logging_cfg())
    return strategy


class _Zeros(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, x, style_source, pool_style_over_depth=False):
        assert pool_style_over_depth
        self.inputs.append((x.clone(), style_source.clone()))
        return torch.zeros_like(x[:, :1])


def _tiny_model():
    from spectramr.models.generators.disentangled_mri import DisentangledMRI

    torch.manual_seed(0)
    model = DisentangledMRI(
        in_channels=2, dim=4, style_dim=4, num_downsample=1, num_res=1, spatial_dims=2
    )
    # The zero-like initial head would hide a change of style.
    torch.nn.init.normal_(next(model.gen.final[0].parameters()), std=0.1)
    return model


def test_validation_decodes_the_scored_slices_and_styles_from_the_central_slab():
    gen = _Zeros()
    strategy = _val_strategy(gen)
    ulf, hf = torch.rand(2, 1, 1, 8, 8, 8)
    strategy.validation_step({"input": ulf, "target": hf})

    x, style_source = gen.inputs[0]
    assert torch.equal(x[:, :1], ulf[..., [0, 1, 2, 6, 7]])
    assert torch.count_nonzero(x[:, 1:]) == 0
    assert torch.equal(style_source, torch.cat((ulf, hf), dim=1)[..., 3:6])


def test_a_scan_decoded_in_chunks_matches_one_call():
    model = _tiny_model().eval()
    batch = _volume_batch()
    scores = {}
    for chunk in (None, 2):
        strategy = _val_strategy(model)
        strategy._val_slice_chunk = chunk
        strategy.validation_step(batch)
        scores[chunk] = strategy._last_visual_pred
    assert torch.allclose(scores[None], scores[2], atol=1e-5)


def test_decoding_only_the_scored_slices_equals_decoding_all_of_them():
    model = _tiny_model().eval()
    strategy = _val_strategy(model)
    batch = _volume_batch()
    strategy.validation_step(batch)

    combined, slab = strategy._reference_feed(batch["input"], batch["target"], "center_slab")
    with torch.no_grad():
        full = model(combined, combined[..., slab], pool_style_over_depth=True)[0]
    previous = strategy._to_4d(full[..., [0, 1, 2, 6, 7]])
    assert torch.allclose(strategy._last_visual_pred, previous, atol=1e-6)


@pytest.mark.parametrize(("mode", "scored"), [("random_slab", [0, 1, 2, 6, 7]), ("random_slice", [0, 1, 2, 3, 5, 6, 7])])
def test_validation_scores_exactly_the_other_slices(mode, scored):
    seen: dict = {}
    strategy = _val_strategy(_Zeros(), ref_mode=mode, iteration=137, seen=seen)
    hf = torch.rand(1, 1, 8, 8, 8)
    hf[..., 3:6] *= 0.1
    out = strategy.validation_step({"input": torch.zeros_like(hf), "target": hf})

    expected = hf[..., scored].permute(0, 4, 1, 2, 3).reshape(len(scored), 1, 8, 8)
    assert torch.equal(seen["target"], expected)
    assert seen["iteration"] == 137
    assert out["val_loss"] == pytest.approx(float(expected.pow(2).mean()), rel=1e-5)
    per_slice = 10 * torch.log10(1.0 / expected.pow(2).mean(dim=(1, 2, 3)))
    assert out["val_psnr"] == pytest.approx(float(per_slice.mean()), rel=1e-4)


@pytest.mark.parametrize("batch", [{"input": torch.zeros(1, 1, 8, 8)}, {}])
def test_validation_refuses_a_missing_side(batch):
    with pytest.raises(ValueError, match="paired ULF input"):
        _val_strategy(_Zeros()).validation_step(batch)


def _run_entry_point(strategy, batch, **kwargs):
    """``_run_validation`` itself, on a 2-D-model config and one loader batch."""
    from spectramr.pipelines.training.validation.run import _run_validation
    from tests.unit.pipelines.test_validation_fail_loud import DataConfigStub, _make_pipeline

    pipeline = _make_pipeline([batch])
    pipeline.config.data = DataConfigStub(patch_size=batch["input"].shape[2:4])
    pipeline.data_loaders["test"] = [dict(batch)]
    return _run_validation(pipeline, strategy, iteration=10, epoch=0, logging_service=None, **kwargs)


def _volume_batch(seed=1):
    gen = torch.Generator().manual_seed(seed)
    return {
        "input": torch.rand(1, 1, 16, 16, 8, generator=gen),
        "target": torch.rand(1, 1, 16, 16, 8, generator=gen),
    }


@pytest.mark.parametrize("split", ["val", "test"])
def test_the_validation_pass_hands_over_the_volume_and_leaks_no_scored_target(split, tmp_path):
    """The test split writes per-batch rows, which must not cut the volume into slices."""
    batch = _volume_batch()
    csv_file = tmp_path / "training_metrics.csv"

    def _run(target):
        strategy = _val_strategy(_tiny_model())
        metrics = _run_entry_point(
            strategy, {**batch, "target": target}, split=split, csv_file=csv_file
        )
        return metrics, strategy._last_visual_pred

    metrics, pred = _run(batch["target"])
    assert pred.shape == (5, 1, 16, 16)
    assert {"val_psnr", "val_loss"} <= set(metrics)

    scored_changed = batch["target"].clone()
    scored_changed[..., [0, 1, 2, 6, 7]] = 1.0 - scored_changed[..., [0, 1, 2, 6, 7]]
    other_metrics, other_pred = _run(scored_changed)
    assert torch.equal(other_pred, pred)
    assert other_metrics["val_loss"] != metrics["val_loss"]

    reference_changed = batch["target"].clone()
    reference_changed[..., 3:6] = 1.0 - reference_changed[..., 3:6]
    _, restyled = _run(reference_changed)
    assert not torch.equal(restyled, pred)


def test_the_reference_slices_move_no_validation_score():
    batch = _volume_batch()
    changed = batch["target"].clone()
    changed[..., 3:6] = 7.0

    first = _run_entry_point(_val_strategy(_Zeros()), batch)
    second = _run_entry_point(_val_strategy(_Zeros()), {**batch, "target": changed})

    assert first["val_psnr"] == second["val_psnr"]
    assert first["val_loss"] == second["val_loss"]


def test_the_validation_pass_refuses_a_batch_with_no_depth_axis():
    batch = {"input": torch.rand(2, 1, 8, 8), "target": torch.rand(2, 1, 8, 8)}
    with pytest.raises(RuntimeError, match="the target itself"):
        _run_entry_point(_val_strategy(_Zeros()), batch)


def test_training_decodes_every_slice_with_one_reference_code_and_trains_its_encoder():

    model = _tiny_model()
    st = _val_strategy(model, ref_mode="center_slab")
    st.env.discriminator = None
    st.env.opt_g = torch.optim.SGD(model.parameters(), 0.1)
    st.loss_computer = weighted_computer(ssim=2.0, hfen=2.0)
    st.loss_computer.compute = lambda pred, target, **_: LossOutput(
        total=(pred - target).abs().mean(), components={}
    )
    st._lambda_recon = 1.0
    st._lambda_content_preservation = st._lambda_ref_consistency = 0.0
    st._ssim_loss = st._hfen_loss = st._content_criterion = st._ref_criterion = torch.nn.L1Loss()

    encoded, styles = [], []
    model.enc_s.register_forward_hook(lambda _m, args, _o: encoded.append(args[0]))
    model.gen.register_forward_pre_hook(lambda _m, args: styles.append(args[1]))
    x, y = torch.rand(2, 2, 1, 16, 16, 8)
    loss = st.train_step({"input": x, "target": y}, epoch=0)[0]["closure"]()
    loss.backward()

    assert [t.shape[0] for t in encoded] == [6]  # 3 reference slices of each of 2 volumes
    per_volume = styles[0].reshape(2, 8, -1)
    assert torch.equal(per_volume, per_volume[:, :1].expand_as(per_volume))
    assert not torch.equal(per_volume[0, 0], per_volume[1, 0])
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.enc_s.model.parameters())


def test_to_4d_folds_a_depth_last_batch_slice_by_slice():
    from spectramr.infrastructure.training.strategies.guided_sr_strategy import (
        GuidedSuperResolutionStrategy,
    )

    vol = torch.randn(2, 1, 6, 4, 3)  # [B, C, H, W, D], D != H != W
    rows = GuidedSuperResolutionStrategy._to_4d(vol)
    assert rows.shape == (6, 1, 6, 4)
    for b in range(2):
        for d in range(3):
            assert torch.equal(rows[b * 3 + d], vol[b, :, :, :, d])


@pytest.mark.parametrize("ref_mode", ["center_slab", "center_slice"])
def test_the_reference_slices_target_moves_only_the_reference_consistency(ref_mode):
    """Their ground truth is in the input channel, so no other training loss scores them."""

    class _Constant(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor(0.5))

        def forward(self, x, style_source, pool_style_over_depth=False):
            return self.value * torch.ones_like(x[:, :1])

    terms: dict[str, list] = {}

    def _record(name):
        def _loss(pred, target):
            value = (pred - target).abs().mean()
            terms.setdefault(name, []).append(float(value))
            return value

        return _loss

    st = _val_strategy(_Constant(), ref_mode=ref_mode)
    st.env.discriminator, st.env.opt_g = None, None
    recon = _record("recon")
    st.loss_computer = weighted_computer(ssim=2.0, hfen=2.0)
    st.loss_computer.compute = lambda pred, target, **_: LossOutput(
        total=recon(pred, target), components={}
    )
    st._lambda_recon = st._lambda_content_preservation = st._lambda_ref_consistency = 1.0
    st._ssim_loss, st._hfen_loss = _record("ssim"), _record("hfen")
    st._ref_criterion, st._content_criterion = _record("ref"), _record("content")

    ulf, hf = torch.rand(2, 1, 1, 8, 8, 8)
    slab = st._reference_feed(ulf, hf, ref_mode)[1]
    changed = hf.clone()
    changed[..., slab] += 3.0
    for target in (hf, changed):
        st.train_step({"input": ulf, "target": target}, epoch=0)[0]["closure"]()

    for name in ("recon", "ssim", "hfen", "content"):
        assert terms[name][0] == terms[name][1], name
    assert terms["ref"][0] != terms["ref"][1]


@pytest.mark.parametrize("whole", [False, None])
def test_windowed_validation_is_refused(whole):
    from types import SimpleNamespace

    sampling = SimpleNamespace(enable_slice_2d=True, val_whole_volume=whole, patch_size=(8, 8, 8))
    with pytest.raises(ValueError, match="val_whole_volume"):
        _val_strategy(_Zeros())._require_whole_scans(sampling)


def _synthetic_arm(tmp_path, depth):
    """experiment_53's YAML on tiny synthetic NIfTI pairs, as ``TrainingSettings``."""
    from pathlib import Path

    import numpy as np
    import yaml

    from spectramr.config.settings import TrainingSettings
    from spectramr.data.index.manifest_v1 import write_v1
    from tests.utils import nifti_fixture as nii

    root = tmp_path / "data"
    rng = np.random.default_rng(0)
    rows = []
    for i in range(10):
        for side in ("lq", "hq"):
            path = root / side / f"s{i}.nii.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            volume = rng.random((32, 32, depth)).astype(np.float32)
            nii.save(nii.Nifti1Image(volume, np.eye(4)), str(path))
        rows.append(
            {
                "path": f"lq/s{i}.nii.gz",
                "subject_id": f"s{i}",
                "contrast": "T1",
                "target_path": f"hq/s{i}.nii.gz",
                "target_contrast": "T1",
                "pairing_status": "paired",
            }
        )
    manifest = write_v1("manifest_from_pairs", root, "flat_nifti", rows, root / "p.json")
    name = "experiments/inprogress/ulf_physics/experiment_53_guided_ulf_to_hf_sr.yaml"
    arm = yaml.safe_load((Path(__file__).parents[5] / name).read_text())
    arm["data"]["source"] = {"root": str(root), "paired_manifest_path": str(manifest)}
    arm["data"]["sampling"]["patch_size"] = [32, 32, 8]
    arm["data"]["staging"] = {"mode": "off"}
    arm["data"]["loader"].update(num_workers=0, persistent_workers=False)
    (tmp_path / "arm.yaml").write_text(yaml.safe_dump(arm, sort_keys=False))
    return TrainingSettings.from_yaml(tmp_path / "arm.yaml")


def test_the_arms_validation_takes_one_reference_slab_per_whole_scan(tmp_path):
    """Real loaders, strategy setup and validation pass; the depth is not a multiple of 8."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from spectramr.core import seeding
    from spectramr.infrastructure.builders.context import BuilderContext
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector,
    )
    from spectramr.infrastructure.training.strategies.guided_sr_strategy import (
        GuidedSuperResolutionStrategy,
    )
    from spectramr.pipelines.training.validation.run import _run_validation

    settings = _synthetic_arm(tmp_path, depth=13)
    model = _tiny_model()
    env = MagicMock()
    env.generator, env.discriminator, env.opt_d, env.losses = model, None, None, {}
    env.config, env.device = settings, torch.device("cpu")

    previous = seeding.active_plan()
    seeding.install_plan(seeding.SeedPlan.for_data(settings))
    try:
        director = DataPipelineDirector(BuilderContext(config=settings, device="cpu"))
        train, val = director.build_dataloaders()
        train_depth = next(iter(train))["input"].shape[-1]
        with patch(
            "spectramr.infrastructure.di.di_container.resolve_service", return_value=MagicMock()
        ):
            strategy = GuidedSuperResolutionStrategy(env=env, device=torch.device("cpu"))
        decoded, encoded = [], []
        model.gen.register_forward_pre_hook(lambda _m, args: decoded.append(args[0].shape[0]))
        model.enc_s.register_forward_hook(lambda _m, args, _o: encoded.append(args[0].shape[0]))
        pipeline = SimpleNamespace(
            ema=None,
            device=torch.device("cpu"),
            config=settings,
            data_loaders={"val": val},
            generator=model,
            models={"generator": model},
        )
        metrics = _run_validation(
            pipeline, strategy, iteration=10, epoch=0, logging_service=None
        )
    finally:
        seeding._ACTIVE = previous

    scans = len(val)
    assert train_depth == 8
    assert metrics["val_batches_attempted"] == scans
    assert encoded == [3, 3] * scans  # the scan's one reference slab, once per chunk
    assert decoded == [8, 2] * scans  # the other 10 of 13 slices, once, in window-sized chunks
    assert strategy._last_visual_pred.shape == (10, 1, 32, 32)
