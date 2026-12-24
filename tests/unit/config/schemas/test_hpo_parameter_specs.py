"""The distribution classes live in ``hpo_parameter_specs`` and stay importable from ``hpo_study``."""

from spectramr.config.schemas import hpo_parameter_specs as specs
from spectramr.config.schemas import hpo_study

_NAMES = ("Uniform", "LogUniform", "IntUniform", "IntLogUniform", "Categorical", "ParameterSpec")


def test_the_old_path_names_the_same_classes() -> None:
    for name in _NAMES:
        assert getattr(hpo_study, name) is getattr(specs, name)
