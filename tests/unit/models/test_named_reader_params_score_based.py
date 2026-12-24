"""ScoreBasedDiffusionGenerator names what it reads, so the resolver can inject sampling_steps."""

import inspect

from spectramr.models.generators.score_based_diffusion_generator import ScoreBasedDiffusionGenerator


def test_sampling_steps_is_a_named_parameter_with_the_old_default() -> None:
    params = inspect.signature(ScoreBasedDiffusionGenerator.__init__).parameters
    assert all(p.kind is not p.VAR_KEYWORD for p in params.values())
    assert params["sampling_steps"].default == 50
    assert params["in_channels"].default == 2
    assert params["features"].default is None
