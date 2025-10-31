"""
Example Usage of SOM Package with Iris Dataset
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

from som import SOM, FeatureImportance, SOMVisualizer


def main():
    print("="*80)
    print(" "*20 + "SOM Analysis Package - Example Usage")
    print("="*80)

    # Load example data
    print("\n[1/4] Loading Iris dataset...")
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = [name.replace(' (cm)', '').title() for name in iris.feature_names]
    class_names = list(iris.target_names)

    # Normalize
    scaler = StandardScaler()
    X_normalized = scaler.fit_transform(X)
    print(f"✓ Loaded: {X.shape[0]} samples, {X.shape[1]} features")

    # Train SOM
    print("\n[2/4] Training SOM...")
    som = SOM(
        grid=(10, 10),
        input_dim=4,
        topology='hexagonal',
        neighborhood='gaussian',
        learning_rate=0.5,
        sigma=5.0,
        random_state=42
    )
    som.fit(X_normalized, n_iterations=1000, verbose=False)
    print("✓ SOM training complete")
    print(f"  QE: {som.quantization_error(X_normalized):.4f}")
    print(f"  TE: {som.topographic_error(X_normalized):.4f}")

    # Calculate importance
    print("\n[3/4] Calculating feature importance...")
    fi = FeatureImportance(som)
    importances = fi.calculate_all(X_normalized, y)
    fi.print_rankings(importances, feature_names)

    # Generate visualizations
    print("\n[4/4] Generating visualizations...")
    viz = SOMVisualizer(som)
    viz.plot_all(X_normalized, y, feature_names, class_names, save_dir='./outputs')

    print("\n" + "="*80)
    print("✓ EXAMPLE COMPLETE!")
    print("="*80)
    print("\n📁 Check ./outputs/ for generated visualizations")


if __name__ == "__main__":
    main()
