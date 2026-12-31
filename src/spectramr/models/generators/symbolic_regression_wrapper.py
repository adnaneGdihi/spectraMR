import importlib.util
import logging
from collections.abc import Mapping
from typing import Any, ClassVar

import torch
import torch.nn as nn

from spectramr.config.schemas.child_node import ChildNode
from spectramr.models.child_slots import ChildSlot
from spectramr.models.construction.child_builder import build_child
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

__all__ = ["HAVE_PYSR", "HAVE_SKLEARN", "SymbolicRegressionWrapper"]

_logger = logging.getLogger(__name__)

# Availability is probed without importing: importing pysr starts juliacall, which must not
# happen at registry import. The import in analyze_residuals then fails loudly, never silently.
HAVE_PYSR = importlib.util.find_spec("pysr") is not None
HAVE_SKLEARN = importlib.util.find_spec("sklearn") is not None
if not HAVE_PYSR:
    _logger.info("pysr is not installed; SymbolicRegressionWrapper.analyze_residuals will raise.")
if not HAVE_SKLEARN:
    _logger.info("scikit-learn is not installed; analyze_residuals on >10 features will raise.")

_DEFAULT_BASE = ChildNode(type="standard_unet")


@register_model(name="symbolic_regression_wrapper", training_mode="reconstruction")
class SymbolicRegressionWrapper(nn.Module, IGenerator):
    """
    Experiment 119: Physics-Discovery (PySR)

    Wraps a base generator and provides functionality to analyze residuals
    using Symbolic Regression (simulated or via PySR if available) to discover
    missing physics terms.
    """

    child_slots: ClassVar[Mapping[str, ChildSlot]] = {
        "base": ChildSlot(forced=frozenset({"in_channels", "out_channels"}), swept=False),
    }

    def __init__(
        self,
        base: ChildNode | Mapping[str, Any] = _DEFAULT_BASE,
        in_channels: int = 1,
        out_channels: int = 1,
    ):
        """
        Args:
            base: ``{type, params}`` of the wrapped generator; the wrapper sets its channels.
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.generator = build_child(
            SymbolicRegressionWrapper,
            "base",
            base,
            forced={"in_channels": in_channels, "out_channels": out_channels},
        )

        self.logger = logging.getLogger(__name__)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.generator(x)

    def analyze_residuals(self, x: torch.Tensor, y_true: torch.Tensor) -> None:
        """
        Analyze residuals between prediction and ground truth to discover physics terms.
        """
        with torch.no_grad():
            y_pred = self.generator(x)
            residual = y_true - y_pred

            # In a real implementation, we would pass 'residual' and 'x' (or features of x)
            # to PySR to find f(x) ~ residual.

            # Log statistics
            mse = torch.mean(residual**2).item()
            self.logger.info(f"Analyzing residuals: MSE={mse:.6f}")

            if not HAVE_PYSR:
                raise ImportError(
                    "analyze_residuals needs pysr, which is not installed (pip install pysr)."
                )
            from pysr import PySRRegressor

            # PySR expects 2D numpy arrays; this is an offline diagnostic, not a training step.
            x_flat = x.reshape(x.size(0), -1).cpu().numpy()
            residual_flat = residual.reshape(residual.size(0), -1).cpu().numpy()

            max_features = 10
            if x_flat.shape[1] > max_features:
                if not HAVE_SKLEARN:
                    raise ImportError(
                        "analyze_residuals reduces >10 features with PCA, which needs "
                        "scikit-learn (not installed)."
                    )
                from sklearn.decomposition import PCA

                x_flat = PCA(n_components=max_features).fit_transform(x_flat)

            model = PySRRegressor(
                niterations=40,
                binary_operators=["+", "-", "*", "/"],
                unary_operators=["sin", "cos", "exp", "log", "sqrt"],
                maxsize=20,
                verbosity=0,
                temp_equation_file=True,
            )
            model.fit(x_flat, residual_flat[:, 0] if residual_flat.ndim > 1 else residual_flat)

            self.logger.info(f"Discovered equations: {model.equations_}")
            self._discovered_equations = model.equations_

    @property
    def name(self) -> str:
        return "symbolic_regression_wrapper"

    def get_parameter_count(self) -> int:
        return self.generator.get_parameter_count()

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return self.generator.get_output_shape(input_shape)
