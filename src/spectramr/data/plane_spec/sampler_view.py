"""The sampler fields of a queue config, as the object the sampler factory reads."""

from __future__ import annotations


def config_to_sampler_view(config):
    """Adapter: expose ``TorchIOQueueConfig.sampler_*`` fields as a
    ``ModeSamplerSchema``-shaped object the Phase-5 factory consumes.

    The factory uses ``getattr(sampler_config, "type")`` etc., so a
    SimpleNamespace works fine — no Pydantic round-trip needed.

    Args:
        config: a :class:`TorchIOQueueConfig` carrying the
            ``sampler_type`` / ``sampler_label_name`` / etc. fields.

    Returns:
        A namespace with the four sampler-config attributes the
        factory reads.
    """
    from types import SimpleNamespace

    return SimpleNamespace(
        type=config.sampler_type,
        label_name=config.sampler_label_name,
        label_probabilities=config.sampler_label_probabilities,
        probability_map=config.sampler_probability_map,
    )
