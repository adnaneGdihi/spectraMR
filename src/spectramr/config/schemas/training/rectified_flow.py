from pydantic import BaseModel, Field


class RectifiedFlowConfig(BaseModel):
    """Reflow schedule of the ``rectified_flow`` strategy (Liu et al. 2023)."""

    model_config = {"protected_namespaces": (), "extra": "forbid", "frozen": True}

    reflow_rounds: int = Field(
        default=1,
        ge=0,
        description="Reflow rounds after the base (1-rectified) phase; 0 trains plain rectified flow.",
    )
    coupling_pairs: int = Field(
        default=1024,
        ge=1,
        description="Couplings (x0, x1 = ODE(x0)) drawn from the model's own flow at each round start.",
    )
    ode_steps: int = Field(
        default=20,
        ge=1,
        le=1000,
        description="Euler steps of the sampler that draws each round's couplings.",
    )
    reflow_start_epoch: int = Field(
        default=1,
        ge=1,
        description="Epoch at which reflow round 1 starts; earlier epochs train on the data coupling.",
    )
    reflow_round_epochs: int = Field(
        default=1,
        ge=1,
        description="Epochs per reflow round; the last round continues until training ends.",
    )
