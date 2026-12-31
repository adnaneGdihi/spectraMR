"""``data.mixed.session_files``: a folder of session files as the measured side of a mixed run."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.real_sessions import RealContrastSchema

__all__ = ["SessionFilesSchema", "check_session_files"]


class SessionFilesSchema(BaseModel):
    """Files of the layout of docs/session_file.rst, such as ``serve --save-sessions`` keeps."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    folder: str = Field(
        description="Folder that holds the session files, every one of which is read."
    )
    contrasts: list[RealContrastSchema] = Field(
        default_factory=list,
        description="The name a protocol has in the files, and the settings its files do not state.",
    )
    num_workers: int = Field(0, ge=0)

    @model_validator(mode="after")
    def _once(self) -> SessionFilesSchema:
        if any(c.slice_mm is not None for c in self.contrasts):
            raise ValueError(
                "data.mixed.session_files.contrasts: slice_mm is not read; the files state voxel_mm"
            )
        for key in ("contrast", "protocol"):
            names = [getattr(c, key) for c in self.contrasts]
            if len(set(names)) != len(names):
                raise ValueError(f"data.mixed.session_files.contrasts repeats a {key}: {names}")
        return self


def check_session_files(data: Any) -> None:
    """Refuse declarations of ``data.mixed.session_files`` the simulated side cannot serve."""
    block = data.mixed.session_files
    held = {p for names in data.scanner_twin.protocol_of.values() for p in names}
    if unknown := sorted({c.protocol for c in block.contrasts} - held):
        raise ValueError(
            f"data.mixed.session_files.contrasts correspond to protocols {unknown}; the simulated "
            f"sessions hold {sorted(held)}"
        )
