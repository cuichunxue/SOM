"""
Feature Importance Calculations for SOM
"""

import numpy as np
from typing import Optional, List, Dict
from .som_core import SOM


class FeatureImportance:
    """
    Calculate feature importance using multiple methods

    Methods
    -------
    - variance: Based on variance across SOM nodes
    - range: Based on range (max-min) across nodes
    - gradient: Based on spatial gradients
    - class_separation: Based on class separability (requires labels)
    - quantization: Based on quantization error contribution

    Examples
    --------
    >>> fi = FeatureImportance(som)
    >>> importance = fi.calculate_all(X, y)
    >>> fi.print_rankings(importance, feature_names)
    """

    def __init__(self, som: SOM):
        self.som = som

    def variance(self) -> np.ndarray:
        """Variance-based importance (fast)"""
        importances = np.var(self.som.weights.reshape(-1, self.som.input_dim), axis=0)
        return importances / np.sum(importances)

    def range(self) -> np.ndarray:
        """Range-based importance (fast)"""
        weights_flat = self.som.weights.reshape(-1, self.som.input_dim)
        importances = np.ptp(weights_flat, axis=0)  # peak-to-peak (max-min)
        return importances / np.sum(importances)

    def gradient(self) -> np.ndarray:
        """Gradient-based importance (most informative)"""
        n_features = self.som.input_dim
        importances = np.zeros(n_features)

        for i in range(n_features):
            feature_map = self.som.weights[:, :, i]

            # Calculate gradients using convolution for speed
            gradient_sum = 0
            for row in range(self.som.grid[0]):
                for col in range(self.som.grid[1]):
                    neighbors = []
                    if row > 0:
                        neighbors.append(feature_map[row-1, col])
                    if row < self.som.grid[0] - 1:
                        neighbors.append(feature_map[row+1, col])
                    if col > 0:
                        neighbors.append(feature_map[row, col-1])
                    if col < self.som.grid[1] - 1:
                        neighbors.append(feature_map[row, col+1])

                    if neighbors:
                        current = feature_map[row, col]
                        gradient_sum += np.sum(np.abs(current - np.array(neighbors)))

            importances[i] = gradient_sum

        return importances / np.sum(importances)

    def class_separation(self, data: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Class separation-based importance (requires labels)"""
        n_features = self.som.input_dim
        importances = np.zeros(n_features)

        unique_classes = np.unique(labels)

        for i in range(n_features):
            class_means = []
            class_sizes = []

            for cls in unique_classes:
                class_mask = labels == cls
                class_vals = data[class_mask, i]
                class_means.append(np.mean(class_vals))
                class_sizes.append(len(class_vals))

            overall_mean = np.mean(data[:, i])

            # Between-class variance
            between_var = np.sum([size * (mean - overall_mean) ** 2
                                 for mean, size in zip(class_means, class_sizes)])

            # Within-class variance
            within_var = 0
            for cls in unique_classes:
                class_mask = labels == cls
                class_vals = data[class_mask, i]
                within_var += np.sum((class_vals - np.mean(class_vals)) ** 2)

            # F-ratio
            if within_var > 0:
                importances[i] = between_var / within_var
            else:
                importances[i] = 0

        if np.sum(importances) > 0:
            return importances / np.sum(importances)
        return importances

    def quantization(self, data: np.ndarray) -> np.ndarray:
        """Quantization error contribution"""
        n_features = self.som.input_dim
        n_samples = len(data)
        importances = np.zeros(n_features)

        bmus = self.som.predict(data)

        for i in range(n_features):
            total_error = 0
            for sample_idx in range(n_samples):
                bmu = bmus[sample_idx]
                sample_val = data[sample_idx, i]
                bmu_val = self.som.weights[bmu[0], bmu[1], i]
                total_error += (sample_val - bmu_val) ** 2

            importances[i] = total_error

        return importances / np.sum(importances)

    def calculate_all(
        self,
        data: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None
    ) -> Dict[str, np.ndarray]:
        """
        Calculate all importance measures

        Parameters
        ----------
        data : np.ndarray, optional
            Training data (required for quantization and class_separation)
        labels : np.ndarray, optional
            Class labels (required for class_separation)

        Returns
        -------
        dict
            Dictionary of importance arrays
        """
        results = {
            'variance': self.variance(),
            'range': self.range(),
            'gradient': self.gradient(),
        }

        if data is not None:
            results['quantization'] = self.quantization(data)

        if data is not None and labels is not None:
            results['class_separation'] = self.class_separation(data, labels)

        return results

    def print_rankings(
        self,
        importances: Dict[str, np.ndarray],
        feature_names: List[str]
    ):
        """Print feature importance rankings"""
        print("\n" + "=" * 80)
        print("FEATURE IMPORTANCE RANKINGS")
        print("=" * 80)

        for method_name, importance in importances.items():
            sorted_indices = np.argsort(importance)[::-1]
            print(f"\n{method_name.upper()}:")
            for rank, idx in enumerate(sorted_indices, 1):
                print(f"  {rank}. {feature_names[idx]:30s} - Score: {importance[idx]:.4f}")

        # Consensus ranking
        print("\n" + "=" * 80)
        print("CONSENSUS RANKING (Average across all methods)")
        print("=" * 80)

        avg_importance = np.mean(list(importances.values()), axis=0)
        sorted_indices = np.argsort(avg_importance)[::-1]

        print()
        for rank, idx in enumerate(sorted_indices, 1):
            print(f"  {rank}. {feature_names[idx]:30s} - Avg Score: {avg_importance[idx]:.4f}")
