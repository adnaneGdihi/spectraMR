"""What the held-out pass writes of a universal mapping network: each output with its units and,
where the network predicts one, its standard deviation."""

from __future__ import annotations

import json
from typing import Any

import torch

from spectramr.core.metrics.registry import shared_metric
from spectramr.core.scan_faults import FAULTS
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.reporting.test_split.slice_writer import case_stems
from spectramr.infrastructure.training.validation_rows import batch_identifiers
from spectramr.models.multi_param.universal_heads import ERROR_OUTPUTS

from .multi_param_acquisition import log_var_of, map_std
from .multi_param_replay import replay_errors
from .multi_param_terms import MAP_UNITS, lookup
from .multi_param_universal import read_request

__all__ = ["export_outputs", "session_fields"]

_IMAGE = "session image scale (times the file attribute 'scale': the scanner's units)"
_MAP_TEXT = {
    "t1": ("ms", "longitudinal relaxation time"),
    "t2": ("ms", "transverse relaxation time"),
    "pd": ("relative", "apparent proton density"),
    "adc": ("mm^2/s", "apparent diffusion coefficient"),
    "perfusion": (_IMAGE, "control minus label"),
}
_ERROR_TEXT = {
    "b0_hz": ("Hz", "off-resonance of the main field"),
    "b1": ("relative to the nominal flip angle", "transmit field"),
    "delay_us": ("us", "gradient delay along x, y, z"),
    "motion": ("mm, degrees", "spread the movement was drawn with (translation, rotation)"),
    "faults": (
        "asinh(strength / scale)",
        "largest strength in the session of each of: "
        + ", ".join(f"{n} [scale {r.scale:g} {r.unit}]" for n, r in FAULTS.items()),
    ),
}
_UNLIKE = (
    "how unlike the healthy training data a voxel is: |image - healthy-model mean| in predicted "
    "standard deviations, averaged over the acquired contrasts. Not a probability of disease, "
    "names none, and rises with noise and anything else the training data lacked."
)
_NO_TRUTH = (
    "measured session: no tissue map, lesion mask or scanner error has a truth; none of them is "
    "validated here; synthesis and healthy_model_image have no fitted gain per contrast, so only "
    "their shape compares with a measured image"
)

Fields = dict[str, tuple[torch.Tensor, str, str]]


def session_fields(cfg: Any, pred: dict[str, torch.Tensor]) -> Fields:
    """Name to ``([B, ...], units, description)``. An output without a description raises."""
    kind = getattr(cfg, "likelihood", "none")
    term_kind = "laplace" if kind == "none" else kind  # the further terms always have one
    out: Fields = {}
    used: set[str] = set()

    def take(key: str) -> torch.Tensor:
        used.add(key)
        return pred[key]

    def std_of(key: str, name: str, units: str, law: str, scale: float = 1.0) -> None:
        text = f"standard deviation of {name} under the {law} likelihood it was trained with"
        out[f"{name}_std"] = (scale * map_std(take(key), law), units, text)

    for name in MAP_UNITS:
        if lookup(pred, name) is None:
            continue
        stored = f"{name}_ms" if f"{name}_ms" in pred else name
        out[stored] = (take(stored), *_MAP_TEXT[name])
        if log_var_of(pred, name) is not None:
            text = f"standard deviation of ln({stored}) under the {kind} likelihood"
            out[f"{stored}_log_std"] = (map_std(take(f"{stored}_log_var"), kind), "1", text)
    if "segmentation" in pred:
        p = torch.sigmoid(take("segmentation"))
        text = "lesion probability of the segmentation head; it is its own uncertainty"
        out["lesion_probability"] = (p, "1", text)
        out["lesion_mask"] = ((p > 0.5).to(torch.uint8), "1", "lesion_probability > 0.5")
    if "contrasts" in pred:
        text = "reconstructed magnitude of each acquired contrast; no uncertainty is predicted"
        out["reconstructed_contrasts"] = (take("contrasts"), _IMAGE, text)
    if "synthesis" in pred:
        text = "the requested contrasts (file attribute 'synthesis_request')"
        out["synthesis"] = (take("synthesis"), _IMAGE, text)
        std_of("synthesis_log_var", "synthesis", _IMAGE, term_kind)
    if "sharp" in pred:
        text = "sharper image; anything in added_detail was not measured"
        out["sharp"] = (take("sharp"), _IMAGE, text)
        std_of("sharp_log_var", "sharp", _IMAGE, term_kind)
    if "added_detail" in pred:
        text = "detail the learned prior added beyond the measured k-space extent; NOT measured"
        out["added_detail"] = (take("added_detail"), _IMAGE, text)
    for name, spec in ERROR_OUTPUTS.items():
        if name in pred:
            units, text = _ERROR_TEXT[name]
            out[name] = (take(name), units, text)
            std_of(f"{name}_log_var", name, units, term_kind, spec.scale)
    if "anomaly" in pred:
        out["unlike_healthy_training_data"] = (take("anomaly"), "standard deviations", _UNLIKE)
        text = "what the model of healthy tissue draws"
        out["healthy_model_image"] = (take("healthy_mean"), _IMAGE, text)
        std_of("healthy_log_var", "healthy_model_image", _IMAGE, term_kind)
    if unknown := sorted(set(pred) - used):
        raise ValueError(f"the network returns {unknown}, which the export has no units for")
    return out


def _first(value: Any) -> Any:
    """The batch's first patient of one entry: numbers are collated to a tensor, texts to a list."""
    if isinstance(value, torch.Tensor):
        return value.reshape(-1)[0].item()
    return value[0] if isinstance(value, (list, tuple)) and value else value


def _request(cfg: Any, batch: Any) -> dict[str, Any]:
    """The acquisition table, and which of its rows ``synthesis`` answers."""
    table = read_batch_field(batch, "acquisition_params")
    if table is None:
        return {}
    rows = [{k: _first(v) for k, v in row.items()} for row in table]
    out = {"acquisition_params": json.dumps(rows, default=str)}
    term = getattr(getattr(cfg, "universal", None), "synthesis", None)
    if term is not None:
        picked = range(len(rows)) if term.contrasts is None else term.contrasts
        out["synthesis_request"] = json.dumps([rows[i] for i in picked], default=str)
    return out


def _measured_checks(cfg: Any, pred: dict[str, torch.Tensor], batch: Any) -> Fields:
    """What can be said of a measured session without tissue truth; empty for a simulated one."""
    if read_batch_field(batch, "free_contrast_gain") is None:
        return {}
    out: Fields = {}
    if (shift := read_batch_field(batch, "contrast_shift_px")) is not None:
        text = "(y, x) shift of each later contrast against the first; reported, not corrected"
        out["contrast_shift_px"] = (shift, "pixel", text)
    if (
        "contrasts" in pred
        and (reference := read_batch_field(batch, "reference_contrasts")) is not None
    ):
        reference = reference.to(pred["contrasts"])
        relative = shared_metric("channelwise_relative_l2_error", reference.device)
        text = "||reconstructed - repetition average|| / ||average||; the average is itself noisy"
        out["error_against_repetition_average"] = (
            relative(pred["contrasts"], reference), "1", text)  # fmt: skip
    if "t1_ms" in pred and getattr(getattr(cfg, "universal", None), "replay", None) is not None:
        request = read_request(batch, None, pred["t1_ms"].device, adc="adc" in pred)
        text = (
            "relative k-space error of each contrast's signal formula of the predicted maps against "
            "the measured lines, one fitted gain per contrast"
        )
        out["replay_relative_error"] = (replay_errors(pred, batch, request), "1", text)
    return out


def export_outputs(
    writer: Any, cfg: Any, pred: dict[str, torch.Tensor], batch: Any, batch_index: int | None
) -> None:
    """One file per item of the batch; the host copy is one per field."""
    fields = {
        k: (v.detach().cpu().numpy(), u, t) for k, (v, u, t) in session_fields(cfg, pred).items()
    }
    size = next(iter(fields.values()))[0].shape[0]
    ids = batch_identifiers(batch, size)
    scale = read_batch_field(batch, "scale")
    # One per item, or one per contrast of a measured session.
    scales = None if scale is None else scale.detach().cpu().reshape(size, -1).squeeze(1).tolist()
    shared = _request(cfg, batch)
    measured = _measured_checks(cfg, pred, batch)
    if measured:
        shared["truth_note"] = _NO_TRUTH
    fields |= {k: (v.detach().cpu().numpy(), u, t) for k, (v, u, t) in measured.items()}
    sources = read_batch_field(batch, "value_sources") if measured else None
    referenced = read_batch_field(batch, "has_reference_contrasts") if measured else None
    note = "standard deviations come from each term's likelihood and are not calibrated"
    for b, stem in enumerate(case_stems(ids, size, "item")):
        attrs = {**shared, "uncertainty_note": note}
        if scales is not None:
            attrs["scale"] = scales[b]
        if sources is not None:
            attrs["value_sources"] = sources[b]
        item = {k: (v[b], u, t) for k, (v, u, t) in fields.items()}
        if referenced is not None and not referenced[b]:
            item.pop("error_against_repetition_average", None)
        writer.add(f"{stem}_b{batch_index}_{b}", item, attrs)
