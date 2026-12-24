"""Config readers shared by the diffusion strategy's setup and validation paths."""

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.utils.training_utils import output_range_enforced


def refuse_output_range_clamp(config: Any) -> None:
    """Raise when a diffusion arm declares the ``[-1, 1]`` output clamp.

    The diffusion strategies have no clamp site, and their prediction may be k-space,
    where an image range does not apply; the declaration would otherwise be inert.
    """
    if output_range_enforced(config):
        raise ConfigurationError(
            "training.diffusion.enforce_output_range: true is not applied by the diffusion "
            "strategies (no clamp site; the prediction may be k-space). Remove the key."
        )


def resolved_once(host: Any, key: str, resolve: Callable[[Any], Any]) -> Any:
    """``resolve(host.config)``, held on ``host`` per config object.

    A frozen ``TrainingSettings`` cannot change under the host, so a value derived from it
    is resolved once per run rather than once per step. Any other config is read live.
    """
    config = host.config
    if not (isinstance(config, BaseModel) and config.model_config.get("frozen")):
        return resolve(config)
    memo = vars(host).setdefault("_config_resolved", {})
    hit = memo.get(key)
    if hit is None or hit[0] is not config:
        hit = memo[key] = (config, resolve(config))
    return hit[1]


def noise_sigma_source(config: Any) -> str:
    """``dc_noise_sigma_source`` from the one owner (``dc_settings.noise_sigma_source``).

    Module-level so a ``MagicMock`` host still runs it.
    """
    from spectramr.infrastructure.physics.dc_settings import noise_sigma_source as _owner

    return _owner(config)
