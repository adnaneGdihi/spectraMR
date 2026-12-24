"""CPU dynamic INT8 export (``spectramr export --format int8_dynamic``)."""

import logging
from pathlib import Path

import torch
from torch import nn

logger = logging.getLogger(__name__)

_QUANTIZED_TYPES = {nn.Linear, nn.GRU, nn.Conv1d}


def export_int8_dynamic(model: nn.Module, output_path: str | Path) -> Path:
    """Dynamic-quantize Linear/GRU/Conv1d weights to qint8 and save ``state_dict`` + repr.

    ``quantize_dynamic`` works on a copy, so ``model`` is unchanged. Host-side, once per export.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    quantized = torch.ao.quantization.quantize_dynamic(
        model.eval().cpu(), _QUANTIZED_TYPES, dtype=torch.qint8
    )
    torch.save({"state_dict": quantized.state_dict(), "model_repr": repr(quantized)}, output_path)
    logger.info("INT8 dynamic-quantized model written to %s", output_path)
    return output_path
