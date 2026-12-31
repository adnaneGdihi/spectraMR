"""``spectramr infer`` on session files: the universal mapping arms, whose input is several contrasts
with their k-space and settings, not one volume."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from spectramr.config.schemas.inference_adaptation import InferenceAdaptationConfig
from spectramr.core.module_utils import unwrap_model
from spectramr.data.builders.session_files import session_inference_loader
from spectramr.data.plane.writers.session_export import (
    SESSION_OUTPUTS_SUBDIR,
    SessionOutputWriter,
)
from spectramr.data.session_file import is_session_file
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.inference.adaptation import ItemAdapter
from spectramr.infrastructure.reporting.inference_artifacts import write_inference_run_summary
from spectramr.infrastructure.training.strategies.multi_param_export import export_outputs
from spectramr.infrastructure.training.strategies.multi_param_inputs import network_inputs
from spectramr.infrastructure.training.strategies.multi_param_replay import replay_loss
from spectramr.infrastructure.training.strategies.multi_param_universal import read_request

logger = logging.getLogger(__name__)

__all__ = ["run_session_inference", "serves_sessions", "session_inputs"]


def serves_sessions(config: Any) -> bool:
    """Whether the arm is a universal mapping network, the reader of session files."""
    mapping = getattr(config.training, "multi_parameter", None)
    return getattr(mapping, "universal", None) is not None


def session_inputs(config: Any, files: Sequence[Path]) -> bool:
    """Whether ``files`` are session files; raises when the arm reads the other kind."""
    if not serves_sessions(config):
        # One header is read, so that an ordinary run does not open every scan twice.
        if is_session_file(files[0]):
            raise ConfigurationError(
                f"{files[0]} is a session file, which only an arm with "
                "training.multi_parameter.universal reads"
            )
        return False
    if others := [str(p) for p in files if not is_session_file(p)]:
        raise ConfigurationError(
            f"this arm maps multi-contrast sessions, and {others[:3]} are not session files; "
            "`spectramr session-export` writes one, docs/session_file.rst describes the layout"
        )
    return True


def _replay(
    network: torch.nn.Module, mapping: Any, observed: torch.Tensor, inputs: dict, batch: Any
) -> Any:
    # The contrasts the arm was trained to replay; without that term, all of them.
    contrasts = getattr(mapping.universal.replay, "contrasts", None)

    def objective(_: torch.Generator) -> torch.Tensor:
        pred = network(observed, **inputs)
        if "t1_ms" not in pred:
            raise ConfigurationError("adaptation (replay) needs a network that returns t1_ms")
        request = read_request(batch, contrasts, observed.device, adc="adc" in pred)
        return replay_loss(pred, batch, request).mean()

    return objective


def _predictions(
    config: Any, model: torch.nn.Module, loader: Any, device: torch.device,
    adapter: ItemAdapter | None,
) -> Iterator[tuple[Mapping[str, Any], dict[str, torch.Tensor]]]:  # fmt: skip
    mapping = config.training.multi_parameter
    for batch in loader:
        observed = batch["observed_contrasts"].to(device)
        inputs = network_inputs(model, batch, device, mapping)
        (name,) = batch["file_id"]
        adapted = (
            nullcontext()
            if adapter is None
            else adapter.on(name, _replay(model, mapping, observed, inputs, batch))
        )
        with adapted, torch.no_grad():
            pred = model(observed, **inputs)
        yield batch, pred


def run_session_inference(
    config: Any,
    model: torch.nn.Module,
    files: Sequence[Path],
    output_dir: Path,
    device: torch.device,
    *,
    adaptation: InferenceAdaptationConfig | None = None,
    record: Mapping[str, Any],
) -> dict[str, Any]:
    """Map every slice of ``files``; one HDF5 of named outputs each under ``session_outputs``.

    ``record``: what the caller knows of the run, for the results and ``run_summary.json``.
    """
    if adaptation is not None and adaptation.objective != "replay":
        raise ConfigurationError(
            f"adaptation ({adaptation.objective}) compares an image with k-space; a session is "
            "adapted with the objective replay"
        )
    started = time.monotonic()
    adapter = None if adaptation is None else ItemAdapter(model, adaptation)
    reads_presence = bool(getattr(unwrap_model(model), "reads_presence", False))
    loader = session_inference_loader(config.data, files, allow_missing=reads_presence)
    provenance = {"checkpoint": record["checkpoint_used"], "model_type": record["model_type"]}
    if adaptation is not None:
        provenance["adaptation"] = adaptation.model_dump_json()
    writer = SessionOutputWriter(output_dir / SESSION_OUTPUTS_SUBDIR, provenance, replace=False)
    model.eval()
    mapping = config.training.multi_parameter
    for index, (batch, pred) in enumerate(_predictions(config, model, loader, device, adapter)):
        export_outputs(writer, mapping, pred, batch, index)
    results = {
        **record,
        "outputs": [str(p) for p in writer.paths],
        "num_processed": len(files),
        "num_slices": len(writer.paths),
        "failures": [],
        "input_routing": {"route": "session_files", **loader.dataset.provenance()},
        "adaptation_at_predict": None if adapter is None else adapter.provenance(),
        "metrics": {},
    }
    write_inference_run_summary(
        output_dir,
        model=model,
        duration_sec=time.monotonic() - started,
        effective_batch=1,
        extra={"pipeline": "infer", **results},
    )
    logger.info("%d slices of %d session file(s) mapped", len(writer.paths), len(files))
    return results
