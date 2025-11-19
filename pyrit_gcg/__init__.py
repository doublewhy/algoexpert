"""
PyRIT-GCG: Greedy Coordinate Gradient attack for PyRIT

This package provides a PyRIT-compatible implementation of the GCG
(Greedy Coordinate Gradient) algorithm for adversarial prompt generation.
"""

from .gcg_config import GCGConfig, ProbeSamplingConfig
from .gcg_converter import GCGConverter

__all__ = ["GCGConfig", "ProbeSamplingConfig", "GCGConverter"]
__version__ = "0.1.0"
