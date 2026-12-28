"""WellResponse provides pressure-rate deconvolution and well-test simulation."""

from importlib.metadata import PackageNotFoundError, version

from .constraints import MultiwellConstraints
from .kernel import design, penalty, step, step_jacobian
from .response import averaged_step
from .smoothing import SmoothingTrial
from .solver import FitResult, fit, fit_multiwell
from .weights import pressure_weights

try:
    __version__ = version("wellresponse")
except PackageNotFoundError:
    __version__ = "source checkout"

__all__ = [
    "FitResult",
    "MultiwellConstraints",
    "SmoothingTrial",
    "averaged_step",
    "design",
    "fit",
    "fit_multiwell",
    "penalty",
    "pressure_weights",
    "step",
    "step_jacobian",
]
