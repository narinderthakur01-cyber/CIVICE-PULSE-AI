"""
Reproducibility utilities and sandbox-safe cache paths for CivicPulse AI.
"""

import os
import random
from pathlib import Path
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(_PROJECT_ROOT / ".matplotlib_cache"))
os.environ.setdefault("KERAS_HOME", str(_PROJECT_ROOT / ".keras_cache"))


def set_global_seed(seed: int = 42, include_tf: bool = False) -> None:
    """Set random seeds for Python, NumPy, and optionally TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if include_tf:
        import tensorflow as tf
        tf.random.set_seed(seed)
