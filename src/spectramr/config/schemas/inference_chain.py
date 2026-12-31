"""The chain file of ``spectramr infer --chain`` and ``serve --chain``: trained stages run in order,
the output of one the input of the next.

.. code-block:: yaml

    chain_version: '1'
    stages:
      - {name: denoise, checkpoint: a/step_00100000.safetensors, input_domain: kspace, output_domain: kspace}
      - {name: recon, checkpoint: b/step_00100000.safetensors, input_domain: kspace, output_domain: image}

A relative path is relative to the chain file.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.io import read_yaml_dict
from spectramr.config.schemas.inference_adaptation import InferenceAdaptationConfig

__all__ = ["ChainStageConfig", "InferenceChainConfig", "read_chain"]

Domain = Literal["kspace", "image"]


class ChainStageConfig(BaseModel):
    """One trained arm of the chain."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    checkpoint: Path
    config: Path | None = Field(
        default=None,
        description="Training YAML; not needed where the run directory holds resolved_config.json.",
    )
    from_yaml: bool = Field(
        default=False, description="Read config even beside a resolved_config.json."
    )
    part: str | None = Field(
        default=None,
        pattern=r"^(generator|ema|stage:.+)$",
        description="Part of the checkpoint to load; default: the one validation graded. "
        "'stage:<name>' takes one stage of a training.multi run, whose own YAML is config.",
    )
    input_domain: Domain = Field(description="What the stage's own loader serves it.")
    output_domain: Domain = Field(description="What its network returns.")
    adapt: InferenceAdaptationConfig | None = Field(
        default=None, description="Adapt this stage's weights to each item."
    )

    @model_validator(mode="after")
    def _a_multi_stage_part_needs_its_own_yaml(self) -> "ChainStageConfig":
        if self.from_yaml and self.config is None:
            raise ValueError(f"stage {self.name!r}: from_yaml needs config")
        if self.part is not None and self.part.startswith("stage:") and not self.from_yaml:
            raise ValueError(
                f"stage {self.name!r}: part {self.part!r} needs config and from_yaml: true; the "
                "settings beside the checkpoint describe the whole training.multi run"
            )
        return self


class InferenceChainConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chain_version: Literal["1"]
    stages: tuple[ChainStageConfig, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _each_stage_reads_what_the_last_wrote(self) -> "InferenceChainConfig":
        names = [s.name for s in self.stages]
        if len(set(names)) != len(names):
            raise ValueError(f"the stages repeat a name: {names}")
        for before, after in zip(self.stages, self.stages[1:], strict=False):
            if before.output_domain != after.input_domain:
                raise ValueError(
                    f"stage {before.name!r} returns {before.output_domain}, and stage "
                    f"{after.name!r} takes {after.input_domain}"
                )
        return self


def read_chain(path: Path) -> InferenceChainConfig:
    """The chain of the file ``path``, its paths resolved; a file that does not exist raises."""
    chain = InferenceChainConfig.model_validate(read_yaml_dict(path))
    stages = []
    for stage in chain.stages:
        found = {
            key: path.parent / value
            for key in ("checkpoint", "config")
            if (value := getattr(stage, key)) is not None
        }
        if absent := [str(p) for p in found.values() if not p.is_file()]:
            raise FileNotFoundError(f"{path}: stage {stage.name!r}: no file {absent}")
        stages.append(stage.model_copy(update=found))
    return chain.model_copy(update={"stages": tuple(stages)})
