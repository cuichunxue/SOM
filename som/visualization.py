"""
Visualization Functions for SOM Analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches
from typing import Optional, Tuple, List, Dict
from .som_core import SOM
from .feature_importance import FeatureImportance


class SOMVisualizer:
    """
    Comprehensive visualization suite for SOM analysis

    Methods
    -------
    - plot_codes: Show feature distribution across nodes
    - plot_mapping: Show sample distribution
    - plot_importance: Show feature importance comparison
    - plot_all: Generate all visualizations

    Examples
    --------
    >>> viz = SOMVisualizer(som)
    >>> viz.plot_all(X, y, feature_names, class_names, save_dir='./output')
    """

    def __init__(self, som: SOM):
        self.som = som

    def plot_codes(
        self,
        feature_names: List[str],
        figsize: Tuple[int, int] = (14, 11),
        save_path: Optional[str] = None
    ):
        """
        Plot codes showing feature distribution

        Parameters
        ----------
        feature_names : list
            Names of features
        figsize : tuple
            Figure size
        save_path : str, optional
            Path to save figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize,
                                        gridspec_kw={'width_ratios': [3, 1]})

        n_features = self.som.input_dim
        weights_normalized = np.zeros_like(self.som.weights)

        # Normalize weights per node
        for i in range(self.som.grid[0]):
            for j in range(self.som.grid[1]):
                node_weights = self.som.weights[i, j]
                node_weights = node_weights - node_weights.min()
                total = np.sum(node_weights)
                if total > 0:
                    weights_normalized[i, j] = node_weights / total
                else:
                    weights_normalized[i, j] = 1.0 / n_features

        # Define colors
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f1c40f', '#9b59b6',
                 '#e67e22', '#1abc9c', '#34495e'][:n_features]

        # Draw nodes
        for i in range(self.som.grid[0]):
            for j in range(self.som.grid[1]):
                coord = self.som.grid_coords[i, j]

                if self.som.topology == 'hexagonal':
                    hex_patch = patches.RegularPolygon(
                        (coord[0], coord[1]), numVertices=6, radius=0.48, orientation=0,
                        facecolor='white', edgecolor='black', linewidth=1.0
                    )
                    ax1.add_patch(hex_patch)
                    radius = 0.4
                else:
                    rect = patches.Rectangle(
                        (coord[0] - 0.45, coord[1] - 0.45), 0.9, 0.9,
                        facecolor='white', edgecolor='black', linewidth=1.0
                    )
                    ax1.add_patch(rect)
                    radius = 0.4

                node_weights = weights_normalized[i, j]

                # Draw pie chart
                start_angle = 0
                for weight, color in zip(node_weights, colors):
                    if weight > 0.01:
                        angle = 360 * weight
                        wedge = patches.Wedge(
                            (coord[0], coord[1]), r=radius,
                            theta1=start_angle, theta2=start_angle + angle,
                            facecolor=color, edgecolor='black', linewidth=0.5
                        )
                        ax1.add_patch(wedge)
                        start_angle += angle

        ax1.set_aspect('equal')
        ax1.set_xlim(-1, self.som.grid[1])
        ax1.set_ylim(-1, self.som.grid[0])
        ax1.set_title('Codes Plot - Feature Distribution Across SOM',
                     fontsize=13, fontweight='bold', pad=15)
        ax1.axis('off')

        # Legend
        legend_elements = []
        for color, name in zip(colors, feature_names):
            feature_idx = colors.index(color)
            avg_weight = np.mean(weights_normalized[:, :, feature_idx])
            legend_elements.append(
                patches.Patch(facecolor=color, edgecolor='black',
                             label=f'{name}\n(avg: {avg_weight:.2f})')
            )

        ax1.legend(handles=legend_elements, loc='upper left',
                  bbox_to_anchor=(-0.15, 1.0),
                  frameon=True, fontsize=10, title='Features', title_fontsize=11)

        # Statistics panel
        ax2.axis('off')

        stats_text = "Feature Statistics:\n" + "="*30 + "\n\n"

        for idx, name in enumerate(feature_names):
            feature_map = self.som.weights[:, :, idx]

            stats_text += f"{name[:20]}\n"
            stats_text += f"  Min:  {feature_map.min():7.3f}\n"
            stats_text += f"  Max:  {feature_map.max():7.3f}\n"
            stats_text += f"  Mean: {feature_map.mean():7.3f}\n"
            stats_text += f"  Std:  {feature_map.std():7.3f}\n\n"

        ax2.text(0.1, 0.95, stats_text, transform=ax2.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='#ecf0f1', alpha=0.8))

        plt.suptitle('Codes Plot', fontsize=15, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"✓ Saved: {save_path}")

        return fig

    def plot_mapping(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        class_names: List[str],
        figsize: Tuple[int, int] = (12, 10),
        save_path: Optional[str] = None
    ):
        """
        Plot sample mapping to SOM nodes

        Parameters
        ----------
        X : np.ndarray
            Data samples
        labels : np.ndarray
            Class labels
        class_names : list
            Names of classes
        figsize : tuple
            Figure size
        save_path : str, optional
            Path to save figure
        """
        fig, ax = plt.subplots(figsize=figsize)

        bmus = self.som.predict(X)

        # Draw grid
        for i in range(self.som.grid[0]):
            for j in range(self.som.grid[1]):
                coord = self.som.grid_coords[i, j]

                if self.som.topology == 'hexagonal':
                    hex_patch = patches.RegularPolygon(
                        (coord[0], coord[1]), numVertices=6, radius=0.48, orientation=0,
                        facecolor='white', edgecolor='black', linewidth=1.0
                    )
                    ax.add_patch(hex_patch)
                else:
                    rect = patches.Rectangle(
                        (coord[0] - 0.45, coord[1] - 0.45), 0.9, 0.9,
                        facecolor='white', edgecolor='black', linewidth=1.0
                    )
                    ax.add_patch(rect)

        # Color mapping
        unique_labels = np.unique(labels)
        color_palette = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#f39c12',
                        '#1abc9c', '#34495e', '#e67e22'][:len(unique_labels)]
        label_colors = {label: color_palette[idx] for idx, label in enumerate(unique_labels)}

        # Plot samples
        for i in range(self.som.grid[0]):
            for j in range(self.som.grid[1]):
                node_mask = (bmus[:, 0] == i) & (bmus[:, 1] == j)

                if np.any(node_mask):
                    node_labels = labels[node_mask]
                    coord = self.som.grid_coords[i, j]

                    class_counts = {label: np.sum(node_labels == label)
                                  for label in unique_labels}

                    y_offset = 0.25
                    for label in unique_labels:
                        if class_counts[label] > 0:
                            class_idx = np.where(unique_labels == label)[0][0] + 1
                            text = str(class_idx) * int(class_counts[label])

                            ax.text(coord[0], coord[1] + y_offset, text,
                                  ha='center', va='center',
                                  color=label_colors[label],
                                  fontsize=9,
                                  fontweight='bold')
                            y_offset -= 0.15

        ax.set_aspect('equal')
        ax.set_xlim(-1, self.som.grid[1])
        ax.set_ylim(-1, self.som.grid[0])
        ax.set_title('Mapping Plot - Sample Distribution',
                    fontsize=14, fontweight='bold', pad=20)

        # Legend
        legend_elements = []
        for idx, (label, name) in enumerate(zip(unique_labels, class_names)):
            legend_elements.append(
                plt.Line2D([0], [0], marker='o', color='w',
                         markerfacecolor=label_colors[label],
                         markersize=10, label=f'{idx+1}: {name}')
            )
        ax.legend(handles=legend_elements, loc='upper left',
                 bbox_to_anchor=(1.02, 1), frameon=True, fontsize=11)

        ax.axis('off')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"✓ Saved: {save_path}")

        return fig

    def plot_importance(
        self,
        importances: Dict[str, np.ndarray],
        feature_names: List[str],
        figsize: Tuple[int, int] = (14, 8),
        save_path: Optional[str] = None
    ):
        """
        Plot feature importance comparison

        Parameters
        ----------
        importances : dict
            Dictionary of importance arrays
        feature_names : list
            Names of features
        figsize : tuple
            Figure size
        save_path : str, optional
            Path to save figure
        """
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.5], hspace=0.3, wspace=0.3)

        # Bar chart comparison
        ax1 = fig.add_subplot(gs[0, :])

        n_features = len(feature_names)
        n_methods = len(importances)

        avg_importances = np.mean(list(importances.values()), axis=0)
        sorted_indices = np.argsort(avg_importances)[::-1]

        x = np.arange(n_features)
        width = 0.15

        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']

        for idx, (method_name, importance) in enumerate(importances.items()):
            sorted_imp = importance[sorted_indices]
            offset = (idx - n_methods/2) * width + width/2
            ax1.bar(x + offset, sorted_imp, width, label=method_name,
                   color=colors[idx % len(colors)], alpha=0.8,
                   edgecolor='black', linewidth=0.5)

        ax1.set_xlabel('Features', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Importance Score', fontsize=11, fontweight='bold')
        ax1.set_title('Feature Importance Comparison Across Methods',
                     fontsize=13, fontweight='bold', pad=15)
        ax1.set_xticks(x)
        ax1.set_xticklabels([feature_names[i] for i in sorted_indices],
                           rotation=45, ha='right')
        ax1.legend(loc='upper right', frameon=True, fontsize=9)
        ax1.grid(True, alpha=0.3, axis='y')
        ax1.set_axisbelow(True)

        # Ranking table
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.axis('tight')
        ax2.axis('off')

        table_data = [['Rank', 'Feature', 'Avg Score']]

        for rank, idx in enumerate(sorted_indices, 1):
            table_data.append([
                str(rank),
                feature_names[idx][:25],
                f'{avg_importances[idx]:.4f}'
            ])

        table = ax2.table(cellText=table_data, cellLoc='left', loc='center',
                         colWidths=[0.15, 0.6, 0.25])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)

        # Style header
        for i in range(3):
            cell = table[(0, i)]
            cell.set_facecolor('#34495e')
            cell.set_text_props(weight='bold', color='white')

        # Style rows
        rank_colors = ['#e74c3c', '#3498db', '#2ecc71']
        for i in range(1, len(table_data)):
            for j in range(3):
                cell = table[(i, j)]
                if i <= 3:
                    cell.set_facecolor(rank_colors[i-1])
                    cell.set_text_props(weight='bold', color='white')
                elif i % 2 == 0:
                    cell.set_facecolor('#ecf0f1')
                else:
                    cell.set_facecolor('#ffffff')

        ax2.set_title('Overall Ranking\n(Average across all methods)',
                     fontsize=11, fontweight='bold', pad=10)

        # Detailed scores table
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.axis('tight')
        ax3.axis('off')

        detailed_data = [['Feature'] + list(importances.keys())]

        for idx in sorted_indices:
            row = [feature_names[idx][:15]]
            for importance in importances.values():
                row.append(f'{importance[idx]:.3f}')
            detailed_data.append(row)

        table2 = ax3.table(cellText=detailed_data, cellLoc='center', loc='center',
                          colWidths=[0.3] + [0.14]*n_methods)
        table2.auto_set_font_size(False)
        table2.set_fontsize(9)
        table2.scale(1, 2)

        # Style header
        for i in range(len(detailed_data[0])):
            cell = table2[(0, i)]
            cell.set_facecolor('#34495e')
            cell.set_text_props(weight='bold', color='white', fontsize=8)

        # Style rows
        for i in range(1, len(detailed_data)):
            for j in range(len(detailed_data[0])):
                cell = table2[(i, j)]
                if i % 2 == 0:
                    cell.set_facecolor('#ecf0f1')
                else:
                    cell.set_facecolor('#ffffff')
                if j == 0:
                    cell.set_text_props(weight='bold')

        ax3.set_title('Detailed Importance Scores by Method',
                     fontsize=11, fontweight='bold', pad=10)

        plt.suptitle('Variable Importance Analysis',
                    fontsize=15, fontweight='bold', y=0.98)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"✓ Saved: {save_path}")

        return fig

    def plot_all(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        feature_names: List[str],
        class_names: List[str],
        save_dir: str = './outputs'
    ):
        """
        Generate all visualizations

        Parameters
        ----------
        X : np.ndarray
            Data samples
        labels : np.ndarray
            Class labels
        feature_names : list
            Names of features
        class_names : list
            Names of classes
        save_dir : str
            Directory to save figures
        """
        import os
        os.makedirs(save_dir, exist_ok=True)

        print("\n" + "=" * 80)
        print("GENERATING VISUALIZATIONS")
        print("=" * 80)

        # Calculate importance
        fi = FeatureImportance(self.som)
        importances = fi.calculate_all(X, labels)

        # Generate plots
        print("\n[1/3] Creating codes plot...")
        self.plot_codes(feature_names, save_path=f'{save_dir}/codes_plot.png')

        print("\n[2/3] Creating mapping plot...")
        self.plot_mapping(X, labels, class_names,
                         save_path=f'{save_dir}/mapping_plot.png')

        print("\n[3/3] Creating importance plot...")
        self.plot_importance(importances, feature_names,
                           save_path=f'{save_dir}/variable_importance.png')

        print("\n" + "=" * 80)
        print("✓ ALL VISUALIZATIONS COMPLETE!")
        print("=" * 80)

        return importances
