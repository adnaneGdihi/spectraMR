"""``_load_strategy_class`` reports the LOAD, not every lookup (issue #619).

The import is cached by ``sys.modules``, but the ``logger.info("Loaded strategy:
...")`` line was not, and several independent callers resolve the strategy in one
process: ``ConfigHealthChecker.check_contrast_conditioning_*``,
``validation.context_resolver``, and ``ModelInitializer``. Every cluster job log
therefore carried two or three "Loaded strategy: DiffusionTrainingStrategy" lines
and read as a repeated import.
"""

from __future__ import annotations

import logging

import pytest

from spectramr.infrastructure.training import strategy_factory
from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

_LOGGER = "spectramr.infrastructure.training.strategy_factory"


@pytest.fixture
def forget_logged_paths():
    """Clear the process-wide announce set so each test starts cold."""
    saved = set(strategy_factory._LOGGED_STRATEGY_PATHS)
    strategy_factory._LOGGED_STRATEGY_PATHS.clear()
    yield
    strategy_factory._LOGGED_STRATEGY_PATHS.clear()
    strategy_factory._LOGGED_STRATEGY_PATHS.update(saved)


def test_repeated_resolution_announces_the_load_once(
    forget_logged_paths, caplog: pytest.LogCaptureFixture
) -> None:
    factory = TrainingStrategyFactory()
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        first = factory._load_strategy_class("diffusion")
        second = factory._load_strategy_class("diffusion")

    assert first is second
    announced = [
        r.message for r in caplog.records if r.message.startswith("Loaded strategy:")
    ]
    assert len(announced) == 1, f"expected one INFO load line, got {announced}"


def test_a_different_strategy_still_announces_itself(
    forget_logged_paths, caplog: pytest.LogCaptureFixture
) -> None:
    """Deduplication is per dotted path, not a global one-shot."""
    factory = TrainingStrategyFactory()
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        factory._load_strategy_class("diffusion")
        factory._load_strategy_class("gan")

    announced = [
        r.message for r in caplog.records if r.message.startswith("Loaded strategy:")
    ]
    assert len(announced) == 2, announced


def test_repeat_resolution_is_still_observable_at_debug(
    forget_logged_paths, caplog: pytest.LogCaptureFixture
) -> None:
    """Silencing the INFO must not silence the event entirely."""
    factory = TrainingStrategyFactory()
    with caplog.at_level(logging.DEBUG, logger=_LOGGER):
        factory._load_strategy_class("diffusion")
        factory._load_strategy_class("diffusion")

    assert any("already loaded" in r.message for r in caplog.records)


def test_unknown_strategy_still_raises(forget_logged_paths) -> None:
    """The dedup path must not swallow a genuine resolution failure (#9)."""
    factory = TrainingStrategyFactory()
    with pytest.raises(ValueError, match="Failed to load strategy class"):
        factory._load_strategy_class("spectramr.nonexistent.module.NoSuchStrategy")


def test_quality_matching_is_registered_and_loadable(forget_logged_paths) -> None:
    """A registry entry whose path does not import is dead on arrival at runtime.

    Asserting membership alone would pass on a typo'd dotted path, so this actually
    loads the class through the production resolver.
    """
    assert "quality_matching" in TrainingStrategyFactory.STRATEGY_CLASS_PATHS
    factory = TrainingStrategyFactory()
    cls = factory._load_strategy_class(
        TrainingStrategyFactory.STRATEGY_CLASS_PATHS["quality_matching"]
    )
    assert cls.__name__ == "QualityMatchingStrategy"


def test_cascaded_diffusion_mode_routes_to_the_cascade_strategy() -> None:
    cls = TrainingStrategyFactory()._load_strategy_class(
        TrainingStrategyFactory.STRATEGY_CLASS_PATHS["cascaded_diffusion"]
    )
    assert cls.__name__ == "CascadedDiffusionStrategy"


class TestDeclaredStrategyClass:
    """``declared_strategy_class`` / ``trains_nothing``: the class answers, not the spelling."""

    def test_settings_view_and_raw_mapping_resolve_the_same_class(self) -> None:
        from types import SimpleNamespace

        from spectramr.infrastructure.training.strategies.conformal_calibration_strategy import (
            ConformalCalibrationStrategy,
        )

        raw = {"training": {"strategy_class": "calibration"}}
        view = SimpleNamespace(training=SimpleNamespace(strategy_class=None, training_mode="calibration"))
        assert strategy_factory.declared_strategy_class(raw) is ConformalCalibrationStrategy
        assert strategy_factory.declared_strategy_class(view) is ConformalCalibrationStrategy

    def test_a_config_naming_no_strategy_resolves_to_none(self) -> None:
        assert strategy_factory.declared_strategy_class({"training": {}}) is None
        assert strategy_factory.declared_strategy_class(object()) is None
        assert strategy_factory.trains_nothing({"training": None}) is False

    def test_a_non_string_name_declares_nothing(self) -> None:
        """schema_reference YAMLs carry a dict here; the dispatchability check owns that report."""
        from unittest.mock import MagicMock

        assert strategy_factory.declared_strategy_class({"training": {"training_mode": {"x": 1}}}) is None
        assert strategy_factory.declared_strategy_class(MagicMock()) is None

    def test_an_unknown_name_raises(self) -> None:
        from spectramr.domain.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError):
            strategy_factory.trains_nothing({"training": {"training_mode": "not_a_real_mode_xyz"}})

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("calibration", True),
            ("validation_badge", True),
            ("twin_dps", False),
            ("hardware_warp_calibration", False),
            ("reconstruction", False),
        ],
    )
    def test_trains_nothing_is_declared_by_exactly_the_certify_only_classes(
        self, name: str, expected: bool
    ) -> None:
        assert strategy_factory.trains_nothing({"training": {"strategy_class": name}}) is expected


class TestTrainingModeBesideStrategyClass:
    """A training_mode beside strategy_class runs only when it names the same class."""

    @staticmethod
    def _resolve(strategy_class: str, training_mode: str) -> type:
        from types import SimpleNamespace

        training = SimpleNamespace(strategy_class=strategy_class, training_mode=training_mode)
        return TrainingStrategyFactory().get_strategy_class(SimpleNamespace(training=training))

    def test_agreeing_mode_resolves_the_declared_class(self) -> None:
        path = TrainingStrategyFactory.STRATEGY_CLASS_PATHS["diffusion"]
        assert self._resolve(path, "diffusion").__name__ == "DiffusionTrainingStrategy"

    @pytest.mark.parametrize("mode", ["reconstruction", "not_a_real_mode_xyz"])
    def test_a_mode_naming_another_class_or_none_refuses(self, mode: str) -> None:
        from spectramr.domain.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError, match="declares two strategies"):
            self._resolve("diffusion", mode)


class TestDeclaredKeyAndNonStrategyPaths:
    """A key is the exact spelling of a resolving strategy; a non-strategy path refuses."""

    @staticmethod
    def _view(strategy_class: str | None, training_mode: str | None = None) -> object:
        from types import SimpleNamespace

        return SimpleNamespace(
            training=SimpleNamespace(strategy_class=strategy_class, training_mode=training_mode)
        )

    @pytest.mark.parametrize("path", ["os.path", "collections.OrderedDict"])
    def test_an_importable_non_strategy_path_refuses(self, path: str) -> None:
        from spectramr.domain.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError, match="not a training strategy"):
            strategy_factory.paradigm_of(self._view(path))

    def test_a_key_is_declared_only_as_spelled_and_resolving(self) -> None:
        assert strategy_factory.declared_strategy_key(self._view("gan")) == "gan"
        assert strategy_factory.declared_strategy_key(self._view("GAN")) == ""
        assert strategy_factory.declared_strategy_key(self._view("diffusion", "reconstruction")) == ""


class TestStrategyBlockRefusal:
    """training.calibrated_qmap resolves only to CalibratedQMapStrategy."""

    @staticmethod
    def _resolve(strategy_class: str | None, training_mode: str | None) -> type:
        from types import SimpleNamespace

        from spectramr.config.schemas.training.calibrated_qmap import CalibratedQMapConfigSchema

        training = SimpleNamespace(
            strategy_class=strategy_class,
            training_mode=training_mode,
            calibrated_qmap=CalibratedQMapConfigSchema(gain_mode="projected"),
        )
        return TrainingStrategyFactory().get_strategy_class(SimpleNamespace(training=training))

    @pytest.mark.parametrize(("sc", "tm"), [("gan", None), (None, "reconstruction")])
    def test_the_block_under_another_strategy_is_refused(self, sc, tm) -> None:
        from spectramr.domain.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError, match="read only by CalibratedQMapStrategy"):
            self._resolve(sc, tm)

    @pytest.mark.parametrize(("sc", "tm"), [("calibrated_qmap", None), (None, "calibrated_qmap")])
    def test_the_block_under_its_strategy_resolves(self, sc, tm) -> None:
        assert self._resolve(sc, tm).__name__ == "CalibratedQMapStrategy"


def test_the_course_forecast_has_no_strategy_class_of_its_own() -> None:
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    assert "course_forecast" not in TrainingStrategyFactory.STRATEGY_CLASS_PATHS
