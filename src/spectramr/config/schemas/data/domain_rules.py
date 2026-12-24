"""Whether the declared ``data.domain.output`` is one the declared route delivers."""

from typing import TYPE_CHECKING

from spectramr.config.schemas.enums import PREPROCESSED_ONLY_OUTPUTS, OutputDomain

if TYPE_CHECKING:
    from spectramr.config.schemas.data import DataConfigSchema


def output_is_read_by_the_route(data: "DataConfigSchema") -> None:
    """Refuse a ``data.domain.output`` the declared route would not deliver."""
    dataset_type, output = data.dataset_type, data.domain.output
    if output in PREPROCESSED_ONLY_OUTPUTS and dataset_type != "preprocessed":
        raise ValueError(
            f"data.domain.output: {output.value} is a conversion only dataset_type "
            f"'preprocessed' performs; dataset_type {dataset_type!r} delivers 'image' or "
            "'kspace'."
        )
    domain = data.domain
    # data.task_type is not a schema field, so an unset input artifact is the reconstruction
    # default: k-space.
    serves_kspace_files = domain.input_artifact in (None, "kspace") or (
        domain.target_artifact == "kspace"
    )
    if dataset_type == "preprocessed" and output == OutputDomain.IMAGE and serves_kspace_files:
        raise ValueError(
            "dataset_type 'preprocessed' with data.domain.output: image would deliver k-space: "
            f"input_artifact={domain.input_artifact!r} (unset means 'kspace'), "
            f"target_artifact={domain.target_artifact!r}. Declare output: kspace, "
            "kspace_complex or kspace_2ch, or name image artifacts (e.g. "
            "'nifti_reconstructed')."
        )
    if output == OutputDomain.GRAPH:
        raise ValueError(
            "data.domain.output: graph is built by the preprocessed dataset, but nothing "
            "downstream takes it: no collation keeps 'target' beside a graph, and no model "
            "or strategy reads batch['graph']. graph_unet builds its own graph from "
            "data.domain.output: image."
        )
