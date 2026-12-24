"""Run-level blocks and declared transforms, as the chain-config reader sees them."""

import inspect
from typing import Any


def _phase_encode_axis_of(config: Any) -> int | None:
    """``data.acquisition.phase_encode_axis`` from a ``TrainingSettings`` or a data config.

    ``config.acquisition`` alone is wrong on a ``TrainingSettings``: there it names
    the top-level acquisition-design block, not the dataset's.
    """
    data = getattr(config, "data", None) or config
    return getattr(getattr(data, "acquisition", None), "phase_encode_axis", None)


class _DataWithRunBlocks:
    """A data config that also answers for the run-level blocks the builder reads.

    The run-level blocks are set explicitly: ``__getattr__`` would forward them to the
    data config, which has neither.
    """

    def __init__(
        self, data: Any, *, undersampling: Any, physics: Any, mrf: Any = None, run: Any = None
    ) -> None:
        self._data = data
        self.undersampling = undersampling
        self.physics = physics
        # Read only by transforms that declare RUN_BLOCK_KWARGS (mrf_spiral_trajectory_sim).
        self.mrf = mrf
        self.run = run

    def __getattr__(self, name: str) -> Any:
        return getattr(self._data, name)


def _inject_run_block_kwargs(name: str, cls: type, kwargs: dict, config: Any) -> dict:
    """Fill the kwargs a transform takes from run-level blocks (its ``RUN_BLOCK_KWARGS``).

    The run block is the one owner, so a YAML entry restating such a kwarg raises.
    """
    owned = getattr(cls, "RUN_BLOCK_KWARGS", None) or {}
    out = dict(kwargs)
    for kwarg, (block, field_name) in owned.items():
        if kwarg in out:
            raise ValueError(
                f"Transform {name!r} takes {kwarg!r} from `{block}.{field_name}`; remove it from "
                "data.processing.transforms so the run block stays its one owner."
            )
        block_cfg = getattr(config, block, None) if isinstance(config, _DataWithRunBlocks) else None
        value = getattr(block_cfg, field_name, None) if block_cfg is not None else None
        if value is None:
            raise ValueError(f"Transform {name!r} requires `{block}.{field_name}` to be set.")
        out[kwarg] = value
    return out


def _inject_run_seed(name: str, cls: type, kwargs: dict, config: Any) -> dict:
    """Give a per-sample-seeded transform the ``data_sample`` root of the SeedPlan, when it takes one.

    Optional, unlike :func:`_inject_run_block_kwargs`: a builder driven without a run
    block passes ``None``, and ``spectramr_io`` raises on the first draw. The run block is the
    one owner, so a YAML entry restating ``run_seed`` raises.
    """
    if "run_seed" not in inspect.signature(cls.__init__).parameters:
        return kwargs
    if "run_seed" in kwargs:
        raise ValueError(
            f"Transform {name!r} takes 'run_seed' from the SeedPlan's data_sample stream; remove it "
            "from data.processing.transforms so the plan stays its one owner."
        )
    return {**kwargs, "run_seed": _run_seed_of(config)}


def _inject_nufft_backend(name: str, cls: type, kwargs: dict, config: Any) -> dict:
    """Give a transform whose constructor takes one ``data.nufft_backend``, its one owner."""
    if not (
        "nufft_backend" in inspect.signature(cls.__init__).parameters
        or getattr(cls, "TAKES_NUFFT_BACKEND", False)
    ):
        return kwargs
    if "nufft_backend" in kwargs:
        raise ValueError(
            f"Transform {name!r} takes 'nufft_backend' from `data.nufft_backend`; remove it from "
            "data.processing.transforms so the data block stays its one owner."
        )
    return {**kwargs, "nufft_backend": config.nufft_backend}


def _run_seed_of(config: Any) -> int | None:
    """The plan's ``data_sample`` root for a builder driven with a run block; ``None`` (a draw raises) without one."""
    run = config.run if isinstance(config, _DataWithRunBlocks) else None
    if run is None:
        return None
    from spectramr.core.seeding import data_sample_root

    return data_sample_root(config)


def _read_declared_transforms(config: Any) -> tuple[bool, dict, list[tuple[str, dict]]]:
    """``data.processing.transforms``: graph encoding apart, every other entry as ``(name, kwargs)``."""
    # ``graph_encoding`` keeps its dedicated fields (its table row mounts it); every other
    # entry resolves through the registry into ``extra_transforms``, and an unknown name raises.
    enable_graph_encoding = False
    graph_config = {}
    extra_transforms: list[tuple[str, dict]] = []
    transforms_config = config.processing.transforms
    if transforms_config:
        from spectramr.data.chain.registry import get_transform

        for t_config in transforms_config:
            if isinstance(t_config, dict):
                t_name = t_config.get("name")
                t_kwargs = dict(t_config.get("kwargs") or {})
                flat = {k: v for k, v in t_config.items() if k not in ("name", "kwargs")}
                flat.update(t_kwargs)
                t_kwargs = flat
            elif hasattr(t_config, "resolved_kwargs"):
                t_name = t_config.name
                t_kwargs = t_config.resolved_kwargs()
            else:  # pragma: no cover - legacy stand-ins
                t_name = getattr(t_config, "name", None)
                t_kwargs = dict(getattr(t_config, "kwargs", {}) or {})

            if not t_name:
                raise ValueError(
                    "data.processing.transforms entry has no 'name'. Each "
                    f"entry must be {{name, kwargs}}; got {t_config!r}. "
                    "(A committed arm spells the key 'type:' -- that never "
                    "resolved and the entry was silently dropped.)"
                )
            # Membership is the validator: raises KeyError listing the
            # registered names, mirroring metrics.compute.
            entry = get_transform(t_name)
            t_kwargs = _inject_run_block_kwargs(t_name, entry.cls, t_kwargs, config)
            t_kwargs = _inject_run_seed(t_name, entry.cls, t_kwargs, config)
            t_kwargs = _inject_nufft_backend(t_name, entry.cls, t_kwargs, config)

            if t_name == "graph_encoding":
                enable_graph_encoding = True
                graph_config = {
                    "k_neighbors": t_kwargs.get("k_neighbors"),
                    "max_nodes": t_kwargs.get("max_nodes"),
                    "run_seed": t_kwargs["run_seed"],
                }
                continue
            extra_transforms.append((t_name, t_kwargs))
    return enable_graph_encoding, graph_config, extra_transforms
