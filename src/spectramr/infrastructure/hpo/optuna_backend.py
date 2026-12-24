"""Optuna study construction and parameter suggestion: the one owner of the sampler/pruner vocabulary.

``SAMPLERS`` and ``PRUNERS`` are the advertised sets; an unknown name raises rather than degrading to
a default. Optuna is imported in its own ``try`` (``HAVE_OPTUNA``), so importing this module never
needs it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

try:
    import optuna

    HAVE_OPTUNA = True
except ImportError:  # pragma: no cover - optuna is required by `spectramr hpo` only
    optuna = None
    HAVE_OPTUNA = False


def _require_optuna() -> Any:
    if not HAVE_OPTUNA:
        raise ImportError(
            "optuna is required for `spectramr hpo`; install it with `pip install optuna`."
        )
    return optuna


def _tpe(seed: int | None) -> Any:
    return _require_optuna().samplers.TPESampler(seed=seed)


def _random(seed: int | None) -> Any:
    return _require_optuna().samplers.RandomSampler(seed=seed)


def _cmaes(seed: int | None) -> Any:
    return _require_optuna().samplers.CmaEsSampler(seed=seed)


def _nsgaii(seed: int | None) -> Any:
    return _require_optuna().samplers.NSGAIISampler(seed=seed)


def _none(fidelity: Any | None) -> Any:
    return _require_optuna().pruners.NopPruner()


def _median(fidelity: Any | None) -> Any:
    # Median prunes from the first rung on; it has no reduction factor.
    return _require_optuna().pruners.MedianPruner(n_warmup_steps=fidelity.min_resource)


def _hyperband(fidelity: Any | None) -> Any:
    return _require_optuna().pruners.HyperbandPruner(
        min_resource=fidelity.min_resource, reduction_factor=fidelity.reduction_factor
    )


def _successive_halving(fidelity: Any | None) -> Any:
    return _require_optuna().pruners.SuccessiveHalvingPruner(
        min_resource=fidelity.min_resource, reduction_factor=fidelity.reduction_factor
    )


SAMPLERS: dict[str, Callable[[int | None], Any]] = {
    "tpe": _tpe,
    "random": _random,
    "cmaes": _cmaes,
    "nsgaii": _nsgaii,
}
PRUNERS: dict[str, Callable[[Any | None], Any]] = {
    "none": _none,
    "median": _median,
    "hyperband": _hyperband,
    "successive_halving": _successive_halving,
}


def _suggest_float(trial: Any, name: str, b: Any) -> float:
    return trial.suggest_float(name, float(b.low), float(b.high))


def _suggest_log_float(trial: Any, name: str, b: Any) -> float:
    return trial.suggest_float(name, float(b.low), float(b.high), log=True)


def _suggest_int(trial: Any, name: str, b: Any) -> int:
    return trial.suggest_int(name, int(b.low), int(b.high))


def _suggest_log_int(trial: Any, name: str, b: Any) -> int:
    return trial.suggest_int(name, int(b.low), int(b.high), log=True)


def _suggest_categorical(trial: Any, name: str, b: Any) -> Any:
    return trial.suggest_categorical(name, list(b.choices))


#: distribution ``kind`` -> suggestion function; an unknown kind raises KeyError.
SUGGEST: dict[str, Callable[[Any, str, Any], Any]] = {
    "uniform": _suggest_float,
    "loguniform": _suggest_log_float,
    "int_uniform": _suggest_int,
    "int_loguniform": _suggest_log_int,
    "categorical": _suggest_categorical,
}


def suggest_params(trial: Any, space: Mapping[str, Any]) -> dict[str, Any]:
    """One value per path from a ``{path: object with kind/low/high/choices}`` mapping."""
    return {path: SUGGEST[b.kind](trial, path, b) for path, b in space.items()}


def make_storage(storage: str | None) -> Any:
    """``journal:<path>`` is an Optuna journal file (safe on shared filesystems); else a storage URL."""
    if storage is None or not storage.startswith("journal:"):
        return storage
    from pathlib import Path

    path = Path(storage.removeprefix("journal:"))
    path.parent.mkdir(parents=True, exist_ok=True)
    opt = _require_optuna()
    return opt.storages.JournalStorage(opt.storages.journal.JournalFileBackend(str(path)))


def existing_trials(name: str, storage: str | None) -> int:
    """How many trials the named study already holds in ``storage`` (0 when it does not exist)."""
    opt = _require_optuna()
    try:
        return len(opt.load_study(study_name=name, storage=make_storage(storage)).trials)
    except KeyError:
        return 0


def load_study(name: str, storage: str | None) -> Any:
    """The existing study ``name`` in ``storage``; raises ``KeyError`` when there is none."""
    return _require_optuna().load_study(study_name=name, storage=make_storage(storage))


def create_study(
    name: str,
    directions: list[str],
    sampler: str,
    seed: int | None,
    pruner: str,
    storage: str | None = None,
    fidelity: Any | None = None,
) -> Any:
    """An Optuna study with explicit directions, sampler and pruner; unknown names raise.

    A pruner other than ``none`` needs ``fidelity`` (its first rung and reduction factor).
    """
    opt = _require_optuna()
    if sampler not in SAMPLERS:
        raise ValueError(f"Unknown sampler {sampler!r}; expected one of {sorted(SAMPLERS)}.")
    if pruner not in PRUNERS:
        raise ValueError(f"Unknown pruner {pruner!r}; expected one of {sorted(PRUNERS)}.")
    if pruner != "none" and fidelity is None:
        raise ValueError(f"pruner {pruner!r} needs a fidelity block (min_resource, reduction_factor).")
    if not directions or any(d not in ("minimize", "maximize") for d in directions):
        raise ValueError(f"directions must be 'minimize'/'maximize' entries; got {directions!r}.")
    return opt.create_study(
        study_name=name,
        storage=make_storage(storage),
        load_if_exists=True,
        directions=directions,
        sampler=SAMPLERS[sampler](seed),
        pruner=PRUNERS[pruner](fidelity),
    )
