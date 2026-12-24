"""Characterisation golden for ``_run_validation`` and ``_percentile_window``.

Recorded on dev before the validation code is split out of ``pipelines/train.py``. Each case
drives the real function with a stub strategy and records the returned metrics, what the stub
saw (shapes after flattening and padding), and every tensor handed to the image sinks. The
functions are found by name in the pipeline family, so this file survives the move.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")

from spectramr.config.schemas.model import ModelConfigSchema  # noqa: E402
from tests.fixtures.golden_compare import check_golden, golden_mismatch, tensor_digest  # noqa: E402
from tests.fixtures.training_pipeline_golden import family_function  # noqa: E402
from tests.utils.config_block_stub import block_stub  # noqa: E402
from tests.utils.data_config_stub import DataConfigStub  # noqa: E402

GOLDEN = "training_pipeline"


def _logging(save: bool = True) -> Any:
    return block_stub(
        "logging",
        log_validation_images=save,
        save_validation_images=save,
        validation_image_interval=1,
        max_images_per_batch=4,
        log_input_images=False,
        log_difference_images=True,
    )


class _Strategy:
    """Pattern-A strategy: metrics from the tensors, a prediction hook for image capture."""

    def __init__(self, *, patch=(8, 8), fail_first=False, forward=None, save=True) -> None:
        self.config = SimpleNamespace(logging=_logging(save), data=DataConfigStub(patch_size=patch))
        self.env = SimpleNamespace(generator=torch.nn.Identity())
        self.seen: list[list[int]] = []
        self.fail_first, self.forward = fail_first, forward

    def validation_step(self, input_batch, target_batch, batch_idx=0):
        self.seen.append(list(input_batch.shape))
        if self.fail_first and batch_idx == 0:
            raise RuntimeError("planted batch failure")
        err = (input_batch - target_batch).abs()
        return {"val_loss": float(err.mean()), "val_psnr": 20.0 + float(err.max())}

    def finalize_validation(self) -> dict:
        return {}

    def _validation_forward(self, input_batch, batch_context, **kwargs):
        return input_batch if self.forward is None else self.forward(input_batch)


def _pipeline(batches: list[dict], *, spatial_dims: int = 2, patch=(8, 8)) -> SimpleNamespace:
    cfg = SimpleNamespace(
        validation=block_stub(
            "validation",
            num_validation_batches=len(batches),
            num_samples=None,
            effective_val_batch_size=1,
        ),
        logging=_logging(),
        data=DataConfigStub(patch_size=patch),
        model=ModelConfigSchema(spatial_dims=spatial_dims),
        metrics=SimpleNamespace(null_space_monitor=None),  # the pass reads the null-space alert knob
    )
    return SimpleNamespace(
        ema=None,
        device=torch.device("cpu"),
        config=cfg,
        data_loaders={"val": batches, "test": batches},
        generator=torch.nn.Identity(),
        models={"generator": torch.nn.Identity()},
    )


def _batches(shape: tuple[int, ...], n: int = 2, seed: int = 0) -> list[dict]:
    g = torch.Generator().manual_seed(seed)
    return [
        {"input": torch.randn(*shape, generator=g), "target": torch.randn(*shape, generator=g)}
        for _ in range(n)
    ]


def _calls(mock: MagicMock) -> list[Any]:
    out = []
    for c in mock.mock_calls:
        payload = {k: tensor_digest(v) for k, v in c.kwargs.items() if isinstance(v, torch.Tensor)}
        payload.update(
            {
                f"arg{i}": tensor_digest(a)
                for i, a in enumerate(c.args)
                if isinstance(a, torch.Tensor)
            }
        )
        out.append([c[0], payload])
    return out


def _drive(strategy, pipeline, tmp_path: Path, *, csv: bool = False, split: str = "val") -> dict:
    run = family_function("_run_validation")
    metrics_service, tb = MagicMock(), MagicMock()
    csv_file = str(tmp_path / "validation_metrics.csv") if csv else None
    try:
        metrics = run(
            pipeline,
            strategy,
            iteration=2,
            epoch=0,
            logging_service=None,
            metrics_service=metrics_service,
            tb_writer=tb,
            csv_file=csv_file,
            split=split,
        )
    except (
        RuntimeError
    ) as exc:  # the loop raises when validation lost a batch; the first line pins it
        metrics = {"raised": type(exc).__name__, "message": str(exc).splitlines()[0]}
    files = {p.name: p.read_text() for p in sorted(tmp_path.glob("*.csv"))}
    return {
        "metrics": metrics,
        "stub_saw": strategy.seen,
        "files": files,
        "metrics_service": _calls(metrics_service),
        "tb_writer": _calls(tb),
    }


def _plain(tp):
    return _drive(_Strategy(), _pipeline(_batches((1, 1, 8, 8))), tp)


def _five_d(tp):
    return _drive(_Strategy(), _pipeline(_batches((1, 1, 3, 8, 8))), tp)


def _padded(tp):
    return _drive(_Strategy(patch=(8, 8)), _pipeline(_batches((1, 1, 6, 8))), tp)


def _failing(tp):
    return _drive(_Strategy(fail_first=True), _pipeline(_batches((1, 1, 8, 8), n=3)), tp)


def _csv(tp):
    return _drive(_Strategy(), _pipeline(_batches((1, 1, 8, 8))), tp, csv=True)


def _held_out(tp):
    return _drive(_Strategy(), _pipeline(_batches((1, 1, 8, 8))), tp, csv=True, split="test")


def _complex_prediction(tp):
    def complex_pred(x):
        return torch.complex(x, x.flip(-1))

    return _drive(_Strategy(forward=complex_pred), _pipeline(_batches((1, 1, 8, 8))), tp)


def _two_channel_prediction(tp):
    return _drive(
        _Strategy(forward=lambda x: torch.cat([x, x * 0.5], dim=1)),
        _pipeline(_batches((1, 1, 8, 8))),
        tp,
    )


CASES = {
    "validation_plain_4d": _plain,
    "validation_five_d_flatten": _five_d,
    "validation_square_pad": _padded,
    "validation_failing_batch": _failing,
    "validation_csv_row": _csv,
    "validation_held_out_split": _held_out,
    "validation_complex_prediction": _complex_prediction,
    "validation_two_channel_prediction": _two_channel_prediction,
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_validation_case_matches_golden(case, tmp_path):
    torch.manual_seed(0)
    check_golden(f"{GOLDEN}/{case}.json", CASES[case](tmp_path))


def _windows() -> dict:
    window = family_function("_percentile_window")
    g = torch.Generator().manual_seed(3)
    constant = torch.full((2, 1, 8, 8), 0.25)
    sparse = torch.zeros(1, 1, 64, 64)
    sparse[0, 0, 3, 4] = 5.0
    frames = {
        "random": torch.randn(4, 1, 8, 8, generator=g),
        "constant": constant,
        "sparse": sparse,
        "single": torch.randn(1, 1, 8, 8, generator=g),
        "nonfinite": torch.tensor([[[[1.0, float("nan")], [2.0, 3.0]]]]),
    }
    return {name: tensor_digest(window(t)) for name, t in frames.items()}


def test_percentile_window_matches_golden():
    check_golden(f"{GOLDEN}/percentile_window.json", _windows())


def test_the_validation_golden_can_go_red(tmp_path):
    """Rule 15: a different outcome must fail the stored golden."""
    torch.manual_seed(0)
    actual = _plain(tmp_path)
    assert not golden_mismatch(f"{GOLDEN}/validation_plain_4d.json", actual)
    actual["stub_saw"] = actual["stub_saw"][:1]
    assert golden_mismatch(f"{GOLDEN}/validation_plain_4d.json", actual)
