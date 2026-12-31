"""``data.scan_import``: how scanner files (DICOM, vendor images, raw k-space) become inputs."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ScanImportConfigSchema(BaseModel):
    """Read by ``spectramr infer`` for an input that is a scanner's own file; ``spectramr
    import-scans`` takes the same options as flags. Training takes its volumes from the manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    volumes: Literal["single", "all"] | tuple[str, ...] = Field(
        default="single",
        description=(
            "Which volumes of a DICOM folder, a Bruker 2dseq or a Philips PAR/REC are served: "
            "'single' takes the only one and refuses several, naming them; 'all' takes each; a "
            "list gives names or shell patterns (`*b1000*`), each of which must match."
        ),
    )
    contrast: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "The one of data.pairing.contrasts a raw file holds. Unset, the arm's only contrast, "
            "or the one the file name carries."
        ),
    )
    readout_axis: Literal["first", "last"] | None = Field(
        default=None,
        description=(
            "Readout axis of the arm's k-space, for raw files: 'first' is H, 'last' is W. Needed "
            "when the arm declares no data.acquisition.phase_encode_axis, and must agree with it."
        ),
    )
    readout_oversampling: Literal["remove", "keep"] | None = Field(
        default=None,
        description=(
            "What to do with a raw readout encoded larger than it is reconstructed: 'remove' cuts "
            "the extra field of view, 'keep' passes it as acquired. Unset, such a file is refused."
        ),
    )
    line_order: Literal["declared", "acquisition"] = Field(
        default="declared",
        description=(
            "'declared' refuses a raw file that does not say which phase encoding each line holds "
            "(every GE P-file, some Bruker sequences). 'acquisition' takes the lines in the order "
            "acquired, which is right for a linear order only."
        ),
    )

    @field_validator("volumes")
    @classmethod
    def _patterns_are_given(cls, value: str | tuple[str, ...]) -> str | tuple[str, ...]:
        if isinstance(value, tuple) and (not value or not all(value) or len({*value}) < len(value)):
            raise ValueError(
                "data.scan_import.volumes lists one or more different, non-empty names"
            )
        return value
