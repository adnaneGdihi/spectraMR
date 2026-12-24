"""Forward the run's ``mask`` seed stream to a generator that names ``seed``."""

from __future__ import annotations

from typing import Any

from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan


def inject_mask_seed(
    config: Any, kwargs: dict[str, Any], model_cls: Any, owners: dict[str, str]
) -> None:
    """Set ``seed`` from the ``mask`` stream unless the arm pinned it by a deprecated spelling.

    ``undersampling.mask_seed`` and ``model_kwargs.seed`` are accepted aliases of
    ``run.seeds.mask``; declaring one of them together with ``run.seeds.mask`` is refused.
    """
    key = getattr(model_cls, "mask_seed_kwarg", None)
    if key is None or "acceleration_config" not in kwargs:
        return
    if getattr(getattr(config, "run", None), "seeds", None) is None:
        return
    plan = SeedPlan.from_settings(config)
    pinned = dict(plan.overrides).get(SeedStream.MASK.value) is not None
    declared = [
        name
        for name, value in (
            ("undersampling.mask_seed", getattr(kwargs["acceleration_config"], "mask_seed", None)),
            (f"model.model_kwargs.{key}", kwargs.get(key)),
        )
        if value is not None
    ]
    if declared and pinned:
        raise ValueError(
            f"run.seeds.mask and {' / '.join(declared)} both pin the mask seed; "
            "declare run.seeds.mask only."
        )
    if declared:
        return
    # 32 bits: the mask generators seed NumPy RandomState, which takes no more.
    kwargs[key] = plan.stream(SeedStream.MASK, "cascade") % 2**32
    owners[key] = "run.seed (stream mask)"
