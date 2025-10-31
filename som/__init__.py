"""
Self-Organizing Map (SOM) Analysis Package - Final Version

Features:
- Fast and stable SOM implementation
- Multiple feature importance calculation methods
- Comprehensive visualization suite
- Easy-to-use API
- Optimized for performance and reliability

Author: Claude
Version: 1.0
"""

from .som_core import SOM
from .feature_importance import FeatureImportance
from .visualization import SOMVisualizer
from .utils import train_som

__version__ = "1.0.0"
__all__ = ["SOM", "FeatureImportance", "SOMVisualizer", "train_som"]
