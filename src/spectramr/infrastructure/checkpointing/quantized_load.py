"""Fake-quantize a freshly loaded model when its checkpoint came out of ``compress_ptq``.

Without this the INT8 child would be scored as fp32 (rule 16): the operation leaves the fp32 master
weights in ``models`` and the scales in ``ops["compress_ptq"]``. Host-side, once per load; the
checkpoint is read a second time because ``restore.weights`` does not expose its state.
"""

from torch import nn

from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.manifest import DECLARED_NONE
from spectramr.infrastructure.checkpointing.ref import CheckpointRef, resolve
from spectramr.models.quantization.export_spec import build_quant_spec, quant_spec_hash
from spectramr.models.quantization.fake_quant import apply_quant_spec


def apply_checkpoint_quantization(model: nn.Module, ref: CheckpointRef) -> bool:
    """Attach the fake-quant ``compress_ptq`` recorded; ``False`` when the file holds none.

    Raises when the rebuilt spec does not hash to ``manifest.export.quant_spec_hash`` (the model
    differs from the one that was calibrated).
    """
    source = resolve(ref)
    state = codecs.read(source)
    entry = (state.get("ops") or {}).get("compress_ptq")
    if entry is None:
        return False
    export = state["meta"]["manifest"]["export"]
    calibration = export["calibration_manifest_sha"]
    spec = build_quant_spec(
        model,
        export["quant_method"],
        pinned_dtype=export["pinned_dtype"],
        normalization=export["normalization_hash"],
        calibration_sha=None if calibration == DECLARED_NONE else calibration,
    )
    if quant_spec_hash(spec) != export["quant_spec_hash"]:
        raise ValueError(
            f"{source}: the model does not match the quantization spec it was calibrated for"
        )
    apply_quant_spec(model, spec, entry)
    return True
