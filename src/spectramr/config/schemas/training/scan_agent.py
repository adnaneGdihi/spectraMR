"""``training.multi_parameter.scan_agent``: a policy that learns which scan a simulated patient
gets next. All data is SIMULATED."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectramr.config.schemas.data.real_sessions import RealSessionsSchema
from spectramr.config.schemas.data.scanner_twin_protocol import ScannerTwinProtocolSchema

from .scan_agent_options import ScanFaultsSchema, ScanRewardSchema, ScanVisitsSchema, check_options
from .scan_settings import ScanSettingsSchema

__all__ = ["ScanAgentSchema"]

_FROZEN = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class ScanActionSchema(BaseModel):
    """One row of the scan menu."""

    model_config = _FROZEN

    scan: ScannerTwinProtocolSchema = Field(description="What is played, as a twin protocol.")
    nex: int = Field(1, ge=1, description="Averages taken by one choice of the row.")


class AgentOptimizerSchema(BaseModel):
    model_config = _FROZEN

    type: str = Field("adam", description="Registered optimizer name.")
    learning_rate: float = Field(3e-4, gt=0)
    weight_decay: float = Field(0.0, ge=0)


class _Algorithm(BaseModel):
    model_config = _FROZEN

    optimizer: AgentOptimizerSchema = Field(default_factory=AgentOptimizerSchema)
    entropy: float = Field(0.01, ge=0, description="Weight of the entropy bonus.")
    value_coef: float = Field(0.5, ge=0, description="Weight of the value network's error.")
    normalise_advantage: bool = Field(
        True, description="Centre and scale each rollout's advantages."
    )


class ContextualBanditSchema(_Algorithm):
    """Each step alone: the reward of that step against a learned baseline."""

    name: Literal["contextual_bandit"]


class ReinforceSchema(_Algorithm):
    name: Literal["reinforce"]
    gamma: float = Field(1.0, gt=0, le=1, description="Discount of later rewards.")


class PPOSchema(_Algorithm):
    name: Literal["ppo"]
    gamma: float = Field(1.0, gt=0, le=1, description="Discount of later rewards.")
    gae_lambda: float = Field(0.95, ge=0, le=1)
    clip: float = Field(0.2, gt=0)
    update_epochs: int = Field(4, ge=1, description="Updates on each collected episode batch.")


class MapperSchema(BaseModel):
    """The trained mapping network the policy reads; ``model`` must describe the same network."""

    model_config = _FROZEN

    checkpoint: str = Field(description="Checkpoint file, or a run directory (its best).")
    training_people: Literal["record", "unknown"] = "record"
    sha256: str | None = None


class PolicyNetworkSchema(BaseModel):
    model_config = _FROZEN

    name: Literal["rl_acquisition_agent", "patch_transformer"] = Field(
        "rl_acquisition_agent",
        description="rl_acquisition_agent: convolutions and a pooled code. patch_transformer: "
        "attention over 8 x 8 patches of the state, so a decision can compare distant regions.",
    )
    image_size: int = Field(64, ge=8, multiple_of=8, description="Side of the state planes.")
    hidden_dim: int = Field(128, ge=1)


class ScanLimitsSchema(BaseModel):
    """Enforced by the environment's action mask, not learned."""

    model_config = _FROZEN

    budget_s: float = Field(gt=0, description="Scan time per patient, the localiser included.")
    sar_max: float | None = Field(
        None,
        gt=0,
        description="Ceiling of the relative SAR, B0^2 sum(flip^2 / pulse) / TR (not W/kg).",
    )
    pulse_ms: float = Field(3.0, gt=0, description="Assumed RF pulse duration of that sum.")
    allow_stop: bool = True


class RecordedPeopleSchema(BaseModel):
    """Measured multi-contrast sessions a trained policy chooses among."""

    model_config = _FROZEN

    reader: RealSessionsSchema = Field(description="How the sessions are read.")
    rows: dict[str, str] = Field(
        min_length=1, description="Menu row to the contrast of the sessions that stands for it."
    )
    session_files: list[str] = Field(
        default_factory=list, description="Session files read instead of reader.manifest."
    )
    preset: str | None = Field(
        None, description="Simulated scanner the state names; unset: the first."
    )
    max_items: int | None = Field(None, ge=1, description="Person-slices at most.")


class EpisodeReportSchema(BaseModel):
    """Validation also writes each person's episode under <output_dir>/scan_agent/episodes/."""

    model_config = _FROZEN

    real: RecordedPeopleSchema | None = Field(
        None, description="Also play measured people, who have no true maps."
    )


class ScanAgentSchema(BaseModel):
    """Episodes start with ``localiser``; the policy then picks menu rows until the time is used
    or it stops."""

    model_config = _FROZEN

    algorithm: Annotated[
        ContextualBanditSchema | ReinforceSchema | PPOSchema, Field(discriminator="name")
    ]
    menu: dict[str, ScanActionSchema] = Field(min_length=2)
    localiser: str = Field(description="Menu row every episode starts with.")
    scanners: list[str] | None = Field(
        None,
        description="Presets of data.scanner_twin the policy chooses one of at its first action; "
        "unset: the item's own preset.",
    )
    actions: Literal["menu", "settings"] = Field(
        "menu",
        description="menu: the policy picks a row. settings: it picks a family and sets it; the "
        "menu then holds the localiser and the sequence the fixed baseline plays.",
    )
    settings: ScanSettingsSchema | None = None
    state: Literal["counts", "settings"] = Field(
        "counts",
        description="counts: the policy reads how often each row or family was scanned. settings: "
        "also the set of scans had, each with its family, timing, angle, b-value, averages, "
        "field, scan time and SNR.",
    )
    state_outputs: list[
        Literal["lesion", "anomaly", "b0_hz", "b1", "delay_us", "motion", "faults"]
    ] = Field(
        default_factory=list,
        description="Further outputs of the mapping network the state reads: the lesion "
        "probability, the unlike-healthy score and estimated scanner errors.",
    )
    visits: ScanVisitsSchema | None = Field(
        None, description="Several visits of a patient whose disease develops; unset: one visit."
    )
    faults: ScanFaultsSchema | None = Field(
        None, description="Faults of the scans that the policy is told or estimates; unset: none."
    )
    redo: bool = Field(
        False,
        description="One more action: discard the last scan and take it again. Without it a repeated "
        "scan is averaged with the one before.",
    )
    mapper: MapperSchema
    joint: bool = Field(False, description="Also train the mapping network on the states reached.")
    mapper_updates: int = Field(1, ge=1, description="joint: mapper updates per rollout.")
    mapper_replay: int = Field(
        1,
        ge=1,
        description="joint: rollout batches kept; the updates after the first draw of them.",
    )
    network: PolicyNetworkSchema = Field(default_factory=PolicyNetworkSchema)
    limits: ScanLimitsSchema
    reward: ScanRewardSchema = Field(default_factory=ScanRewardSchema)
    baselines: list[
        Literal["random", "fixed", "greedy", "best_single", "fisher_design", "best_plan"]
    ] = Field(
        default=["random", "fixed", "best_single"],
        description="Scored beside the policy at the same time budget. actions: settings also "
        "has fisher_design (lowest expected Cramer-Rao bound over training tissue) and best_plan "
        "(the best of plan_candidates random plans on training patients).",
    )
    selection_patients: int = Field(
        8,
        ge=1,
        description="Training patients best_single, best_plan and fisher_design are chosen on.",
    )
    episodes: EpisodeReportSchema | None = Field(
        None, description="Write what the policy, random and fixed did for each person."
    )
    plan_candidates: int = Field(64, ge=1, description="Random plans best_plan chooses from.")
    cache_mb: int = Field(
        1024, ge=0, description="Simulated scans kept on the device, in MiB of their samples."
    )

    @model_validator(mode="after")
    def validate_menu(self) -> ScanAgentSchema:
        if self.localiser not in self.menu:
            raise ValueError(f"scan_agent.localiser {self.localiser!r} is not a menu row")
        if self.episodes is not None and (real := self.episodes.real) is not None:
            if self.actions != "menu":
                raise ValueError(
                    "scan_agent.episodes.real with actions: settings: a measured person cannot "
                    "be scanned again, so only menu rows that name a contrast can be chosen"
                )
            names = {c.contrast for c in real.reader.contrasts}
            if unknown := sorted(set(real.rows) - set(self.menu)):
                raise ValueError(f"scan_agent.episodes.real.rows {unknown} are not menu rows")
            if unknown := sorted(set(real.rows.values()) - names):
                raise ValueError(f"scan_agent.episodes.real.rows names no contrast {unknown}")
            if len(set(real.rows.values())) != len(real.rows):
                raise ValueError("scan_agent.episodes.real.rows gives a contrast to two rows")
            if self.localiser not in real.rows:
                raise ValueError("scan_agent.episodes.real.rows has no contrast for the localiser")
            if real.rows[self.localiser] != real.reader.coil_maps_contrast:
                raise ValueError(
                    "scan_agent.episodes.real.reader.coil_maps_contrast must be the localiser's "
                    f"contrast {real.rows[self.localiser]!r}: the policy has not scanned "
                    f"{real.reader.coil_maps_contrast!r} yet"
                )
            unread = ("test_sessions", "validation_manifest", "num_workers")
            if given := [n for n in unread if getattr(real.reader, n)]:
                raise ValueError(
                    f"scan_agent.episodes.real.reader {given} are not read: name the people in "
                    "session_files or reader.manifest"
                )
        if self.scanners is not None and (
            not self.scanners or len(set(self.scanners)) != len(self.scanners)
        ):
            raise ValueError("scan_agent.scanners needs distinct preset names")
        if len(set(self.state_outputs)) != len(self.state_outputs):
            raise ValueError("scan_agent.state_outputs repeats a name")
        if len(set(self.baselines)) != len(self.baselines):
            raise ValueError("scan_agent.baselines repeats a name")
        if not self.joint and (self.mapper_updates > 1 or self.mapper_replay > 1):
            raise ValueError("scan_agent.mapper_updates and mapper_replay go with joint: true")
        plans = sorted({"fisher_design", "best_plan"} & set(self.baselines))
        if plans and self.actions != "settings":
            raise ValueError(f"scan_agent.baselines {plans} set scans: actions: settings only")
        if (self.actions == "settings") != (self.settings is not None):
            raise ValueError("scan_agent.settings goes with actions: settings")
        if self.actions == "settings":
            if other := sorted(set(self.baselines) & {"greedy", "best_single"}):
                raise ValueError(
                    f"scan_agent.baselines {other} need a menu to choose from; actions: settings "
                    "has random, fixed, fisher_design and best_plan"
                )
            if any(row.nex != 1 for row in self.menu.values()):
                raise ValueError(
                    "scan_agent.actions: settings averages through scan.averages, not nex"
                )
        check_options(self)
        return self
