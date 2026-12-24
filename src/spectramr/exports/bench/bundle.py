"""The engine-ready bench bundle (SPEC-LIFECYCLE-001 Q8)."""

import json
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from spectramr.core.seeding import generator_from_seed
from spectramr.data.splits.split_guard import SplitLeakError
from spectramr.domain.exceptions import ConfigurationError
from spectramr.exports.complex_io import ExportIOContract

MODEL_FILE = "model.onnx"
SLICES_FILE = "slices.pt"
REFERENCE_FILE = "reference.pt"
SITES_FILE = "sites.json"
SLICE_SEED = 0
UNASSIGNED_SITE = "unassigned"


@dataclass(frozen=True)
class BenchBundle:
    """Paths of a written bundle; every file sits directly under ``root``."""

    root: Path
    n_slices: int

    @property
    def model_path(self) -> Path:
        return self.root / MODEL_FILE

    @property
    def slices_path(self) -> Path:
        return self.root / SLICES_FILE

    @property
    def reference_path(self) -> Path:
        return self.root / REFERENCE_FILE

    @property
    def sites_path(self) -> Path:
        return self.root / SITES_FILE


def write_bundle(
    model: nn.Module,
    contract: ExportIOContract,
    n: int,
    out: str | Path,
    *,
    calibration_subjects: Collection[str],
    slice_subjects: Sequence[str],
) -> BenchBundle:
    """Write the ONNX graph, ``n`` packed normalised test slices, FP32 outputs and site labels.

    ``slice_subjects`` names the subject of each of the ``n`` test slices; none may be in
    ``calibration_subjects``. The slices are seeded synthetic tensors of the contract's shape
    (no dataset is read), so the bench measures runtime parity and speed, not reconstruction
    quality. Every slice gets the site label :data:`UNASSIGNED_SITE` until the site rule exists.

    SPEC-LIFECYCLE-001 Q8. Cost class: host-side, once per release; one export, one batched pass.

    Raises:
        SplitLeakError: A test slice's subject is in ``calibration_subjects``.
        ConfigurationError: The contract is not one real input and one real output of batch 1.
        NotImplementedError: A complex spec needs the packing wrapper (SPEC-LIFECYCLE-001 Q5).
    """
    if len(slice_subjects) != n:
        raise ConfigurationError(f"{len(slice_subjects)} slice subjects for n={n} slices")
    leaked = sorted(set(slice_subjects) & set(calibration_subjects))
    if leaked:
        raise SplitLeakError(f"test slices share subjects with calibration: {leaked}")
    specs = (*contract.inputs, *contract.outputs)
    if any(spec.dtype.startswith("complex") for spec in specs):
        raise NotImplementedError("SPEC-LIFECYCLE-001 Q5: complex I/O needs ComplexPackedModule")
    if len(contract.inputs) != 1 or len(contract.outputs) != 1:
        raise ConfigurationError("the bench bundle supports one input and one output")
    shape = contract.inputs[0].shape
    if not all(isinstance(d, int) for d in shape) or shape[0] != 1:
        raise ConfigurationError(f"the input shape must be static with batch 1, got {shape}")

    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    bundle = BenchBundle(root=root, n_slices=n)
    slices = torch.randn(n, *shape, generator=generator_from_seed(SLICE_SEED))
    model.eval()
    with torch.no_grad():
        reference = model(slices.flatten(0, 1)).unflatten(0, (n, 1))
    torch.onnx.export(
        model,
        (slices[0],),
        str(bundle.model_path),
        input_names=[contract.inputs[0].name],
        output_names=[contract.outputs[0].name],
    )
    torch.save(slices, bundle.slices_path)
    torch.save(reference, bundle.reference_path)
    bundle.sites_path.write_text(json.dumps([UNASSIGNED_SITE] * n))
    return bundle
