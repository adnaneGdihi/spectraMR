"""The data domain block: what representation the loader hands the model."""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from spectramr.config.schemas.data.loader import _DATA_SUBBLOCK
from spectramr.config.schemas.enums import GraphRepresentation, OutputDomain


class DataDomainConfigSchema(BaseModel):
    """What representation the loader hands the model.

    Answers the question that decides what the model's first layer even sees:
    image or k-space, how many target channels, which artifact variants, and
    whether the sample is delivered as a graph.

    Leaves drop the redundant suffix -- ``domain.output`` rather than
    ``domain.output_domain`` -- following the ``expose:`` precedent, where the
    block name supplies the noun. It also disambiguates: ``output_domain``
    exists on ``losses`` too, and the two mean different things.

    ``return_image_domain`` is deliberately NOT here. It is a declared knob with
    no reader in ``src/spectramr`` (already carried in ``KNOWN_UNCONSUMED``); its
    only consumers are an offline audit script and
    ``scripts/evaluation/run_test_inference.py``, which raises before reaching
    it (#665). Twelve arms set it and it does nothing. Giving an inert knob a
    tidy home implies it works -- the call made for ``use_async_dataloader`` and
    ``data.test_split``. It stays flat until something reads it or it is deleted.
    """

    model_config = _DATA_SUBBLOCK

    output: OutputDomain = Field(
        default=OutputDomain.IMAGE,
        description=(
            "Domain the loader emits (see OutputDomain). 'kspace_complex', 'kspace_2ch' "
            "and 'graph' are read by dataset_type 'preprocessed' only. Must agree with "
            "what the model declares it consumes -- the audit's domain_alignment check "
            "grades exactly this."
        ),
    )

    target_channels: int = Field(
        default=1,
        ge=1,
        description=(
            "Channels in the target validation/reconstruction image "
            "(1 for RSS, >1 for multi-contrast)."
        ),
    )

    # --- artifact variant selection (overrides the task default) ---
    input_artifact: str | None = Field(
        default=None,
        description="Explicitly select input artifact type (overrides task default).",
    )
    target_artifact: str | None = Field(
        default=None,
        description="Explicitly select target artifact type (overrides task default).",
    )

    file_mix: Literal["refuse", "per_file"] = Field(
        default="refuse",
        description=(
            "A fastMRI file list where some files hold 'kspace' and others only "
            "'reconstruction_rss'/'_esc' (served as images): 'refuse' raises at index build, "
            "'per_file' serves each file in its own domain. Read by the plane's fastMRI source."
        ),
    )

    # --- graph delivery (non-Cartesian encoding) ---
    graph_type: GraphRepresentation | None = Field(
        default=None,
        description="How output 'graph' builds the graph (grid_8 when unset).",
    )
    enable_graph_encoding: bool = Field(
        default=False,
        description="Enable graph-based encoding for non-Cartesian MRI.",
    )
    graph_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Configuration for graph construction (k-NN, radius, ...).",
    )

    @model_validator(mode="after")
    def _graph_knobs_match_the_output(self) -> "DataDomainConfigSchema":
        if self.graph_type is not None and self.output != OutputDomain.GRAPH:
            raise ValueError(
                f"data.domain.graph_type={self.graph_type.value!r} is read only with "
                f"data.domain.output: graph, not {self.output.value!r}."
            )
        if self.output == OutputDomain.GRAPH and self.input_artifact in (None, "kspace"):
            raise ValueError(
                "data.domain.output: graph builds the graph from an image, so it needs "
                "data.domain.input_artifact set to an image artifact (e.g. "
                f"'nifti_reconstructed'), not {self.input_artifact!r}."
            )
        return self
