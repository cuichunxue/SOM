"""
Utility functions for SOM
"""

import numpy as np
from typing import Optional, Tuple
from .som_core import SOM


def train_som(
    data: np.ndarray,
    grid: Tuple[int, int] = (10, 10),
    topology: str = 'hexagonal',
    n_iterations: int = 1000,
    learning_rate: float = 0.5,
    sigma: float = None,
    random_state: Optional[int] = None,
    verbose: bool = True
) -> SOM:
    """
    Convenience function to train a SOM

    Parameters
    ----------
    data : np.ndarray
        Training data (will be normalized)
    grid : tuple
        SOM grid dimensions
    topology : str
        Grid topology
    n_iterations : int
        Training iterations
    learning_rate : float
        Initial learning rate
    sigma : float
        Initial neighborhood radius
    random_state : int
        Random seed
    verbose : bool
        Whether to print progress

    Returns
    -------
    SOM
        Trained SOM object

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> iris = load_iris()
    >>> som = train_som(iris.data, grid=(10, 10), random_state=42)
    """
    # Normalize data
    data_normalized = (data - np.mean(data, axis=0)) / (np.std(data, axis=0) + 1e-8)

    # Create and train SOM
    som = SOM(
        grid=grid,
        input_dim=data.shape[1],
        topology=topology,
        learning_rate=learning_rate,
        sigma=sigma,
        random_state=random_state
    )

    if verbose:
        print(f"\nTraining SOM with {grid[0]}x{grid[1]} grid ({topology} topology)...")

    som.fit(data_normalized, n_iterations=n_iterations, verbose=verbose)

    return som
