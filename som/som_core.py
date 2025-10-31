"""
Core SOM (Self-Organizing Map) implementation
"""

import numpy as np
from typing import Optional, Tuple
import warnings

warnings.filterwarnings('ignore')


class SOM:
    """
    Self-Organizing Map implementation

    Optimized for speed and stability with vectorized operations

    Parameters
    ----------
    grid : tuple
        Dimensions of the SOM grid (rows, cols)
    input_dim : int
        Dimension of input data
    topology : str, default='hexagonal'
        Grid topology: 'rectangular' or 'hexagonal'
    neighborhood : str, default='gaussian'
        Neighborhood function: 'gaussian' or 'bubble'
    learning_rate : float, default=0.5
        Initial learning rate
    sigma : float, optional
        Initial neighborhood radius (default: max(grid)/2)
    random_state : int, optional
        Random seed for reproducibility

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from sklearn.preprocessing import StandardScaler
    >>>
    >>> # Load and normalize data
    >>> iris = load_iris()
    >>> X = StandardScaler().fit_transform(iris.data)
    >>>
    >>> # Create and train SOM
    >>> som = SOM(grid=(10, 10), input_dim=4, random_state=42)
    >>> som.fit(X, n_iterations=1000)
    >>>
    >>> # Get predictions
    >>> bmus = som.predict(X)
    """

    def __init__(
        self,
        grid: Tuple[int, int],
        input_dim: int,
        topology: str = 'hexagonal',
        neighborhood: str = 'gaussian',
        learning_rate: float = 0.5,
        sigma: float = None,
        random_state: Optional[int] = None
    ):
        self.grid = grid
        self.input_dim = input_dim
        self.topology = topology.lower()
        self.neighborhood = neighborhood.lower()
        self.learning_rate_init = learning_rate
        self.random_state = random_state

        if sigma is None:
            sigma = max(grid) / 2.0
        self.sigma_init = sigma

        # Initialize random state
        if random_state is not None:
            np.random.seed(random_state)

        # Initialize weights with small random values
        self.weights = np.random.randn(grid[0], grid[1], input_dim) * 0.1

        # Create grid coordinates (cached for performance)
        self.grid_coords = self._create_grid_coordinates()

        # Precompute distance matrix for stability
        self._distance_matrix = None

        # Training history
        self.training_history = {
            'quantization_errors': [],
            'topographic_errors': []
        }

    def _create_grid_coordinates(self) -> np.ndarray:
        """Create coordinate system for the grid (vectorized)"""
        coords = np.zeros((self.grid[0], self.grid[1], 2))

        if self.topology == 'hexagonal':
            # Hexagonal topology with offset rows
            i_grid, j_grid = np.meshgrid(np.arange(self.grid[0]),
                                         np.arange(self.grid[1]),
                                         indexing='ij')
            coords[:, :, 0] = j_grid + 0.5 * (i_grid % 2)
            coords[:, :, 1] = i_grid * np.sqrt(3) / 2
        else:
            # Rectangular topology
            i_grid, j_grid = np.meshgrid(np.arange(self.grid[0]),
                                         np.arange(self.grid[1]),
                                         indexing='ij')
            coords[:, :, 0] = j_grid
            coords[:, :, 1] = i_grid

        return coords

    def _find_bmu(self, x: np.ndarray) -> Tuple[int, int]:
        """
        Find Best Matching Unit (BMU) - vectorized for speed

        Parameters
        ----------
        x : np.ndarray
            Input vector

        Returns
        -------
        tuple
            (row, col) indices of BMU
        """
        # Vectorized distance calculation
        distances = np.sum((self.weights - x) ** 2, axis=2)
        bmu_idx = np.unravel_index(np.argmin(distances), distances.shape)
        return bmu_idx

    def _get_neighborhood(self, bmu: Tuple[int, int], iteration: int, max_iter: int) -> np.ndarray:
        """
        Calculate neighborhood influence (vectorized)

        Parameters
        ----------
        bmu : tuple
            Best Matching Unit coordinates
        iteration : int
            Current iteration number
        max_iter : int
            Maximum number of iterations

        Returns
        -------
        np.ndarray
            Neighborhood influence matrix
        """
        # Exponential decay for sigma
        sigma = self.sigma_init * np.exp(-iteration / max_iter)

        # Vectorized distance calculation from BMU
        bmu_coord = self.grid_coords[bmu[0], bmu[1]]
        distances = np.sum((self.grid_coords - bmu_coord) ** 2, axis=2)

        if self.neighborhood == 'gaussian':
            # Gaussian neighborhood function
            influence = np.exp(-distances / (2 * sigma ** 2))
        else:
            # Bubble neighborhood function
            influence = (np.sqrt(distances) <= sigma).astype(np.float64)

        return influence

    def _update_weights(
        self,
        x: np.ndarray,
        bmu: Tuple[int, int],
        iteration: int,
        max_iter: int
    ):
        """Update weights (vectorized for performance)"""
        # Exponential decay for learning rate
        learning_rate = self.learning_rate_init * np.exp(-iteration / max_iter)

        # Get neighborhood influence
        influence = self._get_neighborhood(bmu, iteration, max_iter)

        # Vectorized weight update
        influence_3d = influence[:, :, np.newaxis]
        self.weights += learning_rate * influence_3d * (x - self.weights)

    def fit(
        self,
        X: np.ndarray,
        n_iterations: int = 1000,
        verbose: bool = True
    ):
        """
        Train the SOM

        Parameters
        ----------
        X : np.ndarray
            Training data (n_samples, n_features)
        n_iterations : int, default=1000
            Number of training iterations
        verbose : bool, default=True
            Whether to print progress
        """
        n_samples = X.shape[0]

        # Progress tracking
        log_interval = max(1, n_iterations // 10)

        for iteration in range(n_iterations):
            # Random sampling for stochastic training
            idx = np.random.randint(0, n_samples)
            x = X[idx]

            # Find BMU and update weights
            bmu = self._find_bmu(x)
            self._update_weights(x, bmu, iteration, n_iterations)

            # Calculate metrics periodically
            if verbose and (iteration % log_interval == 0 or iteration == n_iterations - 1):
                qe = self.quantization_error(X)
                te = self.topographic_error(X)
                self.training_history['quantization_errors'].append(qe)
                self.training_history['topographic_errors'].append(te)
                print(f"Iteration {iteration:4d}/{n_iterations} - QE: {qe:.4f}, TE: {te:.4f}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Find BMU for each sample in X

        Parameters
        ----------
        X : np.ndarray
            Input data (n_samples, n_features)

        Returns
        -------
        np.ndarray
            Array of BMU indices (n_samples, 2)
        """
        bmus = np.zeros((X.shape[0], 2), dtype=np.int32)
        for i, x in enumerate(X):
            bmus[i] = self._find_bmu(x)
        return bmus

    def quantization_error(self, X: np.ndarray) -> float:
        """
        Calculate average quantization error

        Parameters
        ----------
        X : np.ndarray
            Input data

        Returns
        -------
        float
            Mean quantization error
        """
        errors = []
        for x in X:
            bmu = self._find_bmu(x)
            error = np.linalg.norm(x - self.weights[bmu[0], bmu[1]])
            errors.append(error)
        return np.mean(errors)

    def topographic_error(self, X: np.ndarray) -> float:
        """
        Calculate topographic error

        Parameters
        ----------
        X : np.ndarray
            Input data

        Returns
        -------
        float
            Topographic error (0-1)
        """
        errors = 0
        for x in X:
            # Find distances to all nodes
            distances = np.sum((self.weights - x) ** 2, axis=2).flatten()

            # Find two best matching units
            sorted_indices = np.argsort(distances)
            bmu1_flat = sorted_indices[0]
            bmu2_flat = sorted_indices[1]

            # Convert to 2D coordinates
            bmu1 = np.unravel_index(bmu1_flat, self.grid)
            bmu2 = np.unravel_index(bmu2_flat, self.grid)

            # Check if BMUs are adjacent
            bmu1_coord = self.grid_coords[bmu1[0], bmu1[1]]
            bmu2_coord = self.grid_coords[bmu2[0], bmu2[1]]
            distance = np.linalg.norm(bmu1_coord - bmu2_coord)

            if distance > 1.5:
                errors += 1

        return errors / len(X)
