"""
Evaluation Module for LLM-based Load Forecasting

This module provides:
- Evaluation metrics (MAE, MAPE, RMSE)
- Model comparison utilities
- Visualization functions
- Results aggregation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from datetime import datetime


class ForecastEvaluator:
    """Evaluates and compares forecasting models."""

    def __init__(self, results_dir: str = "results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        self.results: Dict[str, Dict] = {}

    @staticmethod
    def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
        """
        Mean Absolute Error.

        MAE = (1/n) * Σ|actual - predicted|
        """
        return np.mean(np.abs(actual - predicted))

    @staticmethod
    def mape(actual: np.ndarray, predicted: np.ndarray, epsilon: float = 1e-10) -> float:
        """
        Mean Absolute Percentage Error.

        MAPE = (100/n) * Σ|actual - predicted| / |actual|

        Note: Uses epsilon to avoid division by zero
        """
        return np.mean(np.abs((actual - predicted) / (np.abs(actual) + epsilon))) * 100

    @staticmethod
    def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
        """
        Root Mean Squared Error.

        RMSE = sqrt((1/n) * Σ(actual - predicted)²)
        """
        return np.sqrt(np.mean((actual - predicted) ** 2))

    @staticmethod
    def mse(actual: np.ndarray, predicted: np.ndarray) -> float:
        """Mean Squared Error."""
        return np.mean((actual - predicted) ** 2)

    @staticmethod
    def smape(actual: np.ndarray, predicted: np.ndarray) -> float:
        """
        Symmetric Mean Absolute Percentage Error.

        sMAPE = (200/n) * Σ|actual - predicted| / (|actual| + |predicted|)
        """
        numerator = np.abs(actual - predicted)
        denominator = np.abs(actual) + np.abs(predicted)
        return np.mean(2 * numerator / (denominator + 1e-10)) * 100

    @staticmethod
    def r_squared(actual: np.ndarray, predicted: np.ndarray) -> float:
        """R-squared (coefficient of determination)."""
        ss_res = np.sum((actual - predicted) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        return 1 - (ss_res / (ss_tot + 1e-10))

    def calculate_metrics(self, actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
        """
        Calculate all evaluation metrics.

        Args:
            actual: Array of actual values
            predicted: Array of predicted values

        Returns:
            Dictionary with MAE, MAPE, RMSE, MSE, sMAPE, R²
        """
        actual = np.array(actual)
        predicted = np.array(predicted)

        return {
            'mae': self.mae(actual, predicted),
            'mape': self.mape(actual, predicted),
            'rmse': self.rmse(actual, predicted),
            'mse': self.mse(actual, predicted),
            'smape': self.smape(actual, predicted),
            'r_squared': self.r_squared(actual, predicted),
            'n_points': len(actual)
        }

    def evaluate_model(
        self,
        model_name: str,
        actual: np.ndarray,
        predicted: np.ndarray,
        utility_name: str,
        inference_time: Optional[float] = None,
        eval_type: str = 'walkforward'
    ) -> Dict[str, float]:
        """
        Evaluate a single model's predictions.

        Args:
            model_name: Name of the model
            actual: Actual values
            predicted: Predicted values
            utility_name: Name of the utility
            inference_time: Time taken for inference
            eval_type: 'simple' for holdout, 'walkforward' for walk-forward validation

        Returns:
            Dictionary of metrics
        """
        metrics = {
            'model': model_name,
            'utility': utility_name,
            'eval_type': eval_type,
            'mae': self.mae(actual, predicted),
            'mape': self.mape(actual, predicted),
            'rmse': self.rmse(actual, predicted),
            'mse': self.mse(actual, predicted),
            'smape': self.smape(actual, predicted),
            'r_squared': self.r_squared(actual, predicted),
            'n_points': len(actual),
            'inference_time': inference_time
        }

        # Store results with eval_type in key
        key = f"{model_name}_{utility_name}_{eval_type}"
        self.results[key] = {
            'metrics': metrics,
            'actual': actual.tolist(),
            'predicted': predicted.tolist(),
            'eval_type': eval_type
        }

        return metrics

    def evaluate_model_dual(
        self,
        model_name: str,
        utility_name: str,
        actual_simple: np.ndarray,
        predicted_simple: np.ndarray,
        actual_walkforward: np.ndarray,
        predicted_walkforward: np.ndarray,
        inference_time_simple: Optional[float] = None,
        inference_time_walkforward: Optional[float] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate a model using BOTH evaluation approaches.

        Args:
            model_name: Name of the model
            utility_name: Name of the utility
            actual_simple: Actual values for simple holdout (24 points)
            predicted_simple: Predicted values for simple holdout
            actual_walkforward: Actual values for walk-forward (216 points)
            predicted_walkforward: Predicted values for walk-forward
            inference_time_simple: Time for simple holdout
            inference_time_walkforward: Time for walk-forward

        Returns:
            Dictionary with 'simple' and 'walkforward' metrics
        """
        # Evaluate simple holdout
        metrics_simple = self.evaluate_model(
            model_name=model_name,
            actual=actual_simple,
            predicted=predicted_simple,
            utility_name=utility_name,
            inference_time=inference_time_simple,
            eval_type='simple'
        )

        # Evaluate walk-forward
        metrics_walkforward = self.evaluate_model(
            model_name=model_name,
            actual=actual_walkforward,
            predicted=predicted_walkforward,
            utility_name=utility_name,
            inference_time=inference_time_walkforward,
            eval_type='walkforward'
        )

        return {
            'simple': metrics_simple,
            'walkforward': metrics_walkforward
        }

    def get_comparison_table(self, eval_type: str = None, include_model_type: bool = True) -> pd.DataFrame:
        """
        Create a comparison table of all models.

        Args:
            eval_type: Filter by 'simple', 'walkforward', or None for all
            include_model_type: Add column distinguishing Foundation vs LLM models

        Returns:
            DataFrame with model comparison
        """
        rows = []
        for key, result in self.results.items():
            rows.append(result['metrics'])

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)

        # Filter by eval_type if specified
        if eval_type and 'eval_type' in df.columns:
            df = df[df['eval_type'] == eval_type]

        # Add model_type column (Foundation vs LLM)
        if include_model_type and 'model' in df.columns:
            foundation_patterns = ['chronos', 'moirai', 'timesfm', 'lag-llama', 'ttm', 'time-llm', 'timegpt', 'sarima', 'prophet', 'naive']
            df['model_type'] = df['model'].apply(
                lambda x: 'Foundation' if any(p in x.lower() for p in foundation_patterns) else 'LLM'
            )

        # Reorder columns
        cols = ['model', 'model_type', 'utility', 'eval_type', 'mae', 'mape', 'rmse', 'n_points', 'smape', 'r_squared', 'inference_time']
        cols = [c for c in cols if c in df.columns]

        return df[cols].sort_values(['utility', 'eval_type', 'mae'])

    def get_comparison_table_dual(self) -> pd.DataFrame:
        """
        Create a comparison table showing BOTH evaluation approaches side by side.

        Returns:
            DataFrame with simple and walkforward metrics for each model
        """
        simple_df = self.get_comparison_table(eval_type='simple')
        wf_df = self.get_comparison_table(eval_type='walkforward')

        if simple_df.empty and wf_df.empty:
            return pd.DataFrame()

        # Rename columns for merge
        if not simple_df.empty:
            simple_df = simple_df.rename(columns={
                'mae': 'mae_simple', 'mape': 'mape_simple', 'rmse': 'rmse_simple',
                'n_points': 'n_points_simple', 'inference_time': 'time_simple'
            })
            simple_df = simple_df.drop(columns=['eval_type', 'smape', 'r_squared', 'mse'], errors='ignore')

        if not wf_df.empty:
            wf_df = wf_df.rename(columns={
                'mae': 'mae_walkforward', 'mape': 'mape_walkforward', 'rmse': 'rmse_walkforward',
                'n_points': 'n_points_walkforward', 'inference_time': 'time_walkforward'
            })
            wf_df = wf_df.drop(columns=['eval_type', 'smape', 'r_squared', 'mse'], errors='ignore')

        # Merge
        if not simple_df.empty and not wf_df.empty:
            merged = pd.merge(simple_df, wf_df, on=['model', 'utility'], how='outer')
        elif not simple_df.empty:
            merged = simple_df
        else:
            merged = wf_df

        # Reorder columns
        cols = ['model', 'utility',
                'mae_simple', 'mape_simple', 'rmse_simple', 'n_points_simple',
                'mae_walkforward', 'mape_walkforward', 'rmse_walkforward', 'n_points_walkforward']
        cols = [c for c in cols if c in merged.columns]

        return merged[cols].sort_values(['utility', 'mae_walkforward'])

    def get_best_model_per_utility(self, eval_type: str = 'walkforward') -> Dict[str, str]:
        """
        Get the best performing model for each utility based on MAE.

        Args:
            eval_type: 'simple' or 'walkforward'

        Returns:
            Dictionary mapping utility to best model name
        """
        df = self.get_comparison_table(eval_type=eval_type)
        if df.empty:
            return {}

        best_models = {}
        for utility in df['utility'].unique():
            utility_df = df[df['utility'] == utility]
            best_idx = utility_df['mae'].idxmin()
            best_models[utility] = utility_df.loc[best_idx, 'model']

        return best_models

    def get_best_model_per_utility_dual(self) -> Dict[str, Dict[str, str]]:
        """
        Get the best performing model for each utility for BOTH evaluation approaches.

        Returns:
            Dictionary with 'simple' and 'walkforward' best models per utility
        """
        return {
            'simple': self.get_best_model_per_utility(eval_type='simple'),
            'walkforward': self.get_best_model_per_utility(eval_type='walkforward')
        }

    def get_model_rankings(self, metric: str = 'mae') -> pd.DataFrame:
        """Rank models by average performance across utilities."""
        df = self.get_comparison_table()

        # Calculate average metric per model
        avg_metrics = df.groupby('model')[metric].mean().sort_values()

        rankings = pd.DataFrame({
            'model': avg_metrics.index,
            f'avg_{metric}': avg_metrics.values,
            'rank': range(1, len(avg_metrics) + 1)
        })

        return rankings

    def plot_predictions_comparison(
        self,
        utility_name: str,
        timestamps: Optional[pd.DatetimeIndex] = None,
        save_path: Optional[str] = None,
        top_n: int = 8,
        context_data: Optional[pd.DataFrame] = None,
        eval_type: str = 'walkforward'
    ) -> plt.Figure:
        """
        Plot actual vs predicted values for top N models.
        Professional styling with compact legend.

        Args:
            utility_name: Name of the utility
            timestamps: Timestamps for x-axis
            save_path: Path to save the figure
            top_n: Number of top models to show (by MAE)
            context_data: Optional historical data to show before test period
            eval_type: 'simple' or 'walkforward'

        Returns:
            Matplotlib figure
        """
        plt.style.use('seaborn-v0_8-whitegrid')

        # Get all results for this utility and eval_type, sort by MAE
        utility_results = []
        actual = None
        for key, result in self.results.items():
            # Filter by utility and eval_type
            if utility_name in key and result.get('eval_type', 'walkforward') == eval_type:
                if actual is None:
                    actual = np.array(result['actual'])
                utility_results.append({
                    'model': result['metrics']['model'],
                    'predicted': np.array(result['predicted']),
                    'mae': result['metrics']['mae']
                })

        if actual is None or not utility_results:
            print(f"No results found for {utility_name}")
            fig, ax = plt.subplots(figsize=(12, 6))
            return fig

        # Sort by MAE and take top N
        utility_results.sort(key=lambda x: x['mae'])
        top_results = utility_results[:top_n]

        # Create figure with better sizing
        if context_data is not None:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5),
                                            gridspec_kw={'width_ratios': [1, 2]})
        else:
            fig, ax2 = plt.subplots(figsize=(14, 6))

        # Professional color palette
        colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c', '#f39c12',
                  '#1abc9c', '#34495e', '#e91e63']

        # Create x-axis labels
        if timestamps is not None:
            x = range(len(actual))
            x_labels = [t.strftime('%H:%M') for t in timestamps]
        else:
            x = range(len(actual))
            x_labels = [f'{i}:00' for i in range(len(actual))]

        # Plot context (historical data) if provided
        if context_data is not None:
            context_vals = context_data['load'].values[-72:]  # Last 3 days
            ax1.plot(range(len(context_vals)), context_vals, 'b-', linewidth=1.5, alpha=0.7)
            ax1.axvline(x=len(context_vals)-24, color='red', linestyle='--', alpha=0.5, label='Forecast Start')
            ax1.set_xlabel('Hours (Context Window)', fontsize=10)
            ax1.set_ylabel('Load (MW)', fontsize=10)
            ax1.set_title('Historical Context (72h)', fontsize=11, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            ax1.legend(fontsize=8)

        # Plot actual values
        ax2.plot(x, actual, 'k-', linewidth=2.5, label='Actual', marker='o',
                markersize=5, markerfacecolor='white', markeredgewidth=2)

        # Plot top N predictions
        for i, result in enumerate(top_results):
            model_name = result['model']
            # Shorten long model names
            short_name = model_name.replace('claude-', 'C:').replace('gemini-', 'G:').replace('gpt-', 'GPT:')
            if len(short_name) > 20:
                short_name = short_name[:18] + '..'

            mae = result['mae']
            label = f"{short_name} (MAE:{mae:.0f})"

            ax2.plot(x, result['predicted'], '--', linewidth=1.8, label=label,
                    color=colors[i % len(colors)], alpha=0.85, marker='s',
                    markersize=3, markevery=3)

        # Styling
        ax2.set_xlabel('Hour', fontsize=11)
        ax2.set_ylabel('Load (MW)', fontsize=11)

        # Title based on evaluation type
        if eval_type == 'simple':
            title = f'Simple Holdout - {utility_name.upper()}\n(24 test points, Top {top_n} Models)'
        else:
            n_points = len(actual)
            n_windows = n_points // 24
            title = f'Walk-Forward Validation - {utility_name.upper()}\n({n_points} points, {n_windows} windows, Top {top_n} Models)'

        ax2.set_title(title, fontsize=12, fontweight='bold')

        # Compact legend
        ax2.legend(loc='upper right', fontsize=8, ncol=2, framealpha=0.9,
                  borderaxespad=0.5, handlelength=1.5)

        # X-axis ticks
        ax2.set_xticks(range(0, len(actual), 3))
        ax2.set_xticklabels([x_labels[i] for i in range(0, len(x_labels), 3)], rotation=45, ha='right')

        ax2.grid(True, alpha=0.3)

        # Add annotation for best model
        best = top_results[0]
        ax2.annotate(f"Best: {best['model']}\nMAE: {best['mae']:.1f}",
                    xy=(0.02, 0.98), xycoords='axes fraction',
                    fontsize=9, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
            print(f"Saved plot to {save_path}")

        plt.close(fig)
        return fig

    def plot_metrics_comparison(
        self,
        metric: str = 'mae',
        save_path: Optional[str] = None,
        top_n: int = 15,
        eval_type: str = 'walkforward'
    ) -> plt.Figure:
        """
        Horizontal bar chart comparing top N models by a specific metric.
        Handles 100+ models gracefully by showing only the best performers.

        Args:
            metric: Metric to compare ('mae', 'mape', 'rmse')
            save_path: Path to save the figure
            top_n: Number of top models to display (default 15)
            eval_type: 'simple' or 'walkforward'

        Returns:
            Matplotlib figure
        """
        plt.style.use('seaborn-v0_8-whitegrid')
        df = self.get_comparison_table(eval_type=eval_type)

        if df.empty:
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center')
            return fig

        # Get average metric per model across utilities
        model_avg = df.groupby('model')[metric].mean().sort_values()

        # Take top N (best = lowest for MAE/MAPE/RMSE)
        top_models = model_avg.head(top_n)

        # Create horizontal bar chart (better for many categories)
        fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.4)))

        # Color by model type (foundation vs LLM)
        colors = []
        for model in top_models.index:
            if any(x in model.lower() for x in ['chronos', 'moirai', 'timesfm', 'lag-llama', 'ttm', 'time-llm', 'timegpt']):
                colors.append('#3498db')  # Blue for foundation
            else:
                colors.append('#e74c3c')  # Red for LLM

        bars = ax.barh(range(len(top_models)), top_models.values, color=colors, edgecolor='black', linewidth=0.5)

        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, top_models.values)):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                   f'{val:.1f}', va='center', fontsize=9)

        ax.set_yticks(range(len(top_models)))
        ax.set_yticklabels(top_models.index, fontsize=9)
        ax.set_xlabel(f'{metric.upper()} (lower is better)', fontsize=11)
        ax.set_title(f'Top {top_n} Models by {metric.upper()} ({eval_type.title()} Evaluation)\n'
                    f'Blue = Foundation Models | Red = LLM Models',
                    fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        ax.invert_yaxis()  # Best at top

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
            print(f"Saved plot to {save_path}")

        plt.close(fig)
        return fig

    def plot_metrics_heatmap(
        self,
        metric: str = 'mae',
        save_path: Optional[str] = None,
        top_n: int = 30,
        eval_type: str = 'walkforward'
    ) -> plt.Figure:
        """
        Heatmap showing metric values across models and utilities.
        Great for visualizing 100+ models in a compact format.

        Args:
            metric: Metric to compare ('mae', 'mape', 'rmse')
            save_path: Path to save the figure
            top_n: Number of top models to display
            eval_type: 'simple' or 'walkforward'

        Returns:
            Matplotlib figure
        """
        plt.style.use('seaborn-v0_8-whitegrid')
        df = self.get_comparison_table(eval_type=eval_type)

        if df.empty:
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center')
            return fig

        # Get top N models by average metric
        model_avg = df.groupby('model')[metric].mean().sort_values()
        top_model_names = model_avg.head(top_n).index.tolist()

        # Filter to top models
        df_filtered = df[df['model'].isin(top_model_names)]

        # Pivot for heatmap
        pivot = df_filtered.pivot(index='model', columns='utility', values=metric)

        # Sort by average
        pivot['avg'] = pivot.mean(axis=1)
        pivot = pivot.sort_values('avg')
        pivot = pivot.drop('avg', axis=1)

        # Create heatmap
        fig, ax = plt.subplots(figsize=(10, max(8, top_n * 0.35)))

        im = ax.imshow(pivot.values, cmap='RdYlGn_r', aspect='auto')

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label(f'{metric.upper()} (lower is better)', fontsize=10)

        # Set ticks
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, fontsize=10, rotation=45, ha='right')
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=9)

        # Add value annotations
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f'{val:.0f}', ha='center', va='center',
                           fontsize=8, color='black' if val > pivot.values.mean() else 'white')

        ax.set_title(f'Model Performance Heatmap - {metric.upper()} ({eval_type.title()})\n'
                    f'Top {top_n} Models (Green = Better)',
                    fontsize=12, fontweight='bold')

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
            print(f"Saved heatmap to {save_path}")

        plt.close(fig)
        return fig

    def plot_strategy_comparison(
        self,
        save_path: Optional[str] = None,
        eval_type: str = 'walkforward'
    ) -> plt.Figure:
        """
        Compare prompting strategies across LLM models.
        Groups results by strategy to show which approach works best.

        Args:
            save_path: Path to save the figure
            eval_type: 'simple' or 'walkforward'

        Returns:
            Matplotlib figure
        """
        plt.style.use('seaborn-v0_8-whitegrid')
        df = self.get_comparison_table(eval_type=eval_type)

        if df.empty:
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center')
            return fig

        # Extract strategy from model name (format: strategy-llm)
        strategies = ['llmtime', 'promptcast', 'cot', 'fewshot', 'nl', 'expert', 'patchinstruct', 'extknowledge']

        strategy_data = []
        for strategy in strategies:
            strategy_models = df[df['model'].str.startswith(strategy, na=False)]
            if len(strategy_models) > 0:
                strategy_data.append({
                    'strategy': strategy,
                    'mae_mean': strategy_models['mae'].mean(),
                    'mae_std': strategy_models['mae'].std(),
                    'mape_mean': strategy_models['mape'].mean(),
                    'rmse_mean': strategy_models['rmse'].mean(),
                    'count': len(strategy_models)
                })

        if not strategy_data:
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.text(0.5, 0.5, 'No LLM strategy data available', ha='center', va='center')
            return fig

        strategy_df = pd.DataFrame(strategy_data).sort_values('mae_mean')

        # Create grouped bar chart
        fig, axes = plt.subplots(1, 3, figsize=(15, 6))

        # MAE comparison
        ax = axes[0]
        bars = ax.barh(strategy_df['strategy'], strategy_df['mae_mean'],
                      xerr=strategy_df['mae_std'], color='#3498db', edgecolor='black', capsize=3)
        ax.set_xlabel('MAE (lower is better)', fontsize=10)
        ax.set_title('MAE by Strategy', fontsize=11, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')

        # MAPE comparison
        ax = axes[1]
        ax.barh(strategy_df['strategy'], strategy_df['mape_mean'],
               color='#e74c3c', edgecolor='black')
        ax.set_xlabel('MAPE % (lower is better)', fontsize=10)
        ax.set_title('MAPE by Strategy', fontsize=11, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')

        # RMSE comparison
        ax = axes[2]
        ax.barh(strategy_df['strategy'], strategy_df['rmse_mean'],
               color='#2ecc71', edgecolor='black')
        ax.set_xlabel('RMSE (lower is better)', fontsize=10)
        ax.set_title('RMSE by Strategy', fontsize=11, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')

        plt.suptitle(f'Prompting Strategy Comparison ({eval_type.title()} Evaluation)',
                    fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
            print(f"Saved strategy comparison to {save_path}")

        plt.close(fig)
        return fig

    def plot_llm_comparison(
        self,
        save_path: Optional[str] = None,
        eval_type: str = 'walkforward'
    ) -> plt.Figure:
        """
        Compare LLM backends (GPT, Claude, Gemini, LLaMA) across all strategies.
        Shows which LLM family performs best overall.

        Args:
            save_path: Path to save the figure
            eval_type: 'simple' or 'walkforward'

        Returns:
            Matplotlib figure
        """
        plt.style.use('seaborn-v0_8-whitegrid')
        df = self.get_comparison_table(eval_type=eval_type)

        if df.empty:
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center')
            return fig

        # Extract LLM from model name
        llm_patterns = {
            'GPT-5.2': 'gpt-5.2',
            'GPT-5-mini': 'gpt-5-mini',
            'GPT-4.1': 'gpt-4.1',
            'O4-mini': 'o4-mini',
            'Claude-Opus': 'claude-opus',
            'Claude-Sonnet': 'claude-sonnet',
            'Claude-Haiku': 'claude-haiku',
            'Gemini-3-Flash': 'gemini-3-flash',
            'Gemini-2.5-Flash': 'gemini-2.5-flash',
            'Gemini-2.5-Pro': 'gemini-2.5-pro',
            'LLaMA-4-Maverick': 'llama-4-maverick',
            'LLaMA-4-Scout': 'llama-4-scout',
        }

        llm_data = []
        for llm_name, pattern in llm_patterns.items():
            llm_models = df[df['model'].str.contains(pattern, case=False, na=False)]
            if len(llm_models) > 0:
                llm_data.append({
                    'llm': llm_name,
                    'mae_mean': llm_models['mae'].mean(),
                    'mae_std': llm_models['mae'].std(),
                    'mape_mean': llm_models['mape'].mean(),
                    'count': len(llm_models)
                })

        if not llm_data:
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.text(0.5, 0.5, 'No LLM data available', ha='center', va='center')
            return fig

        llm_df = pd.DataFrame(llm_data).sort_values('mae_mean')

        # Color by provider
        colors = []
        for llm in llm_df['llm']:
            if 'GPT' in llm or 'O4' in llm:
                colors.append('#10a37f')  # OpenAI green
            elif 'Claude' in llm:
                colors.append('#d4a27f')  # Anthropic tan
            elif 'Gemini' in llm:
                colors.append('#4285f4')  # Google blue
            elif 'LLaMA' in llm:
                colors.append('#7c3aed')  # Meta purple
            else:
                colors.append('#6b7280')

        fig, ax = plt.subplots(figsize=(12, max(6, len(llm_df) * 0.5)))

        bars = ax.barh(llm_df['llm'], llm_df['mae_mean'],
                      xerr=llm_df['mae_std'], color=colors, edgecolor='black', capsize=3)

        # Add value labels
        for bar, val in zip(bars, llm_df['mae_mean']):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                   f'{val:.1f}', va='center', fontsize=9)

        ax.set_xlabel('MAE (lower is better)', fontsize=11)
        ax.set_title(f'LLM Backend Comparison ({eval_type.title()} Evaluation)\n'
                    f'Green=OpenAI | Tan=Anthropic | Blue=Google | Purple=Meta',
                    fontsize=12, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
            print(f"Saved LLM comparison to {save_path}")

        plt.close(fig)
        return fig

    def plot_foundation_vs_llm(
        self,
        save_path: Optional[str] = None,
        eval_type: str = 'walkforward'
    ) -> plt.Figure:
        """
        Compare Foundation Models vs LLM-based Models.
        Shows overall performance difference between model categories.

        Args:
            save_path: Path to save the figure
            eval_type: 'simple' or 'walkforward'

        Returns:
            Matplotlib figure
        """
        plt.style.use('seaborn-v0_8-whitegrid')
        df = self.get_comparison_table(eval_type=eval_type)

        if df.empty:
            fig, ax = plt.subplots(figsize=(14, 6))
            ax.text(0.5, 0.5, 'No data available', ha='center', va='center')
            return fig

        # Categorize models
        foundation_patterns = ['chronos', 'moirai', 'timesfm', 'lag-llama', 'ttm', 'time-llm', 'timegpt']

        df['model_type'] = df['model'].apply(
            lambda x: 'Foundation' if any(p in x.lower() for p in foundation_patterns) else 'LLM-based'
        )

        # Create comparison
        fig, axes = plt.subplots(1, 3, figsize=(15, 6))

        for idx, metric in enumerate(['mae', 'mape', 'rmse']):
            ax = axes[idx]

            # Box plot for each category
            foundation_data = df[df['model_type'] == 'Foundation'][metric].values
            llm_data = df[df['model_type'] == 'LLM-based'][metric].values

            data = [foundation_data, llm_data] if len(foundation_data) > 0 and len(llm_data) > 0 else []
            labels = ['Foundation\nModels', 'LLM-based\nModels']

            if data:
                bp = ax.boxplot(data, labels=labels, patch_artist=True)
                bp['boxes'][0].set_facecolor('#3498db')
                bp['boxes'][1].set_facecolor('#e74c3c')

                # Add mean markers
                means = [np.mean(d) for d in data]
                ax.scatter([1, 2], means, marker='D', color='white', edgecolor='black', s=100, zorder=5)

                # Add count annotation
                ax.text(1, ax.get_ylim()[1] * 0.95, f'n={len(foundation_data)}', ha='center', fontsize=9)
                ax.text(2, ax.get_ylim()[1] * 0.95, f'n={len(llm_data)}', ha='center', fontsize=9)

            ax.set_ylabel(metric.upper(), fontsize=11)
            ax.set_title(f'{metric.upper()} Distribution', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')

        plt.suptitle(f'Foundation Models vs LLM-based Models ({eval_type.title()} Evaluation)\n'
                    f'Diamond = Mean | Box = Quartiles',
                    fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
            print(f"Saved Foundation vs LLM comparison to {save_path}")

        plt.close(fig)
        return fig

    def plot_error_distribution(
        self,
        utility_name: str,
        save_path: Optional[str] = None,
        top_n: int = 6
    ) -> plt.Figure:
        """Plot error distributions for top N models with professional styling."""
        plt.style.use('seaborn-v0_8-whitegrid')

        # Get results and sort by MAE
        models_data = []
        for key, result in self.results.items():
            if utility_name in key:
                actual = np.array(result['actual'])
                predicted = np.array(result['predicted'])
                errors = actual - predicted
                models_data.append({
                    'model': result['metrics']['model'],
                    'errors': errors,
                    'actual': actual,
                    'predicted': predicted,
                    'mae': result['metrics']['mae']
                })

        if not models_data:
            print(f"No results found for {utility_name}")
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            return fig

        # Sort by MAE and take top N
        models_data.sort(key=lambda x: x['mae'])
        models_data = models_data[:top_n]

        # Shorten model names
        for data in models_data:
            name = data['model']
            short = name.replace('claude-', 'C:').replace('gemini-', 'G:').replace('gpt-', 'GPT:')
            data['short_name'] = short[:15] + '..' if len(short) > 15 else short

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c', '#f39c12', '#1abc9c']

        # 1. MAE Bar Chart (top left)
        ax = axes[0, 0]
        names = [d['short_name'] for d in models_data]
        maes = [d['mae'] for d in models_data]
        bars = ax.barh(names, maes, color=colors[:len(models_data)], edgecolor='black', linewidth=0.5)
        ax.set_xlabel('Mean Absolute Error (MAE)', fontsize=10)
        ax.set_title('Model Performance Ranking', fontsize=11, fontweight='bold')
        ax.invert_yaxis()
        # Add value labels
        for bar, mae in zip(bars, maes):
            ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height()/2,
                   f'{mae:.0f}', va='center', fontsize=9)
        ax.grid(True, alpha=0.3, axis='x')

        # 2. Box plot of errors (top right)
        ax = axes[0, 1]
        error_data = [data['errors'] for data in models_data]
        bp = ax.boxplot(error_data, labels=[d['short_name'] for d in models_data],
                       patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_ylabel('Forecast Error (MW)', fontsize=10)
        ax.set_title('Error Distribution by Model', fontsize=11, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.5, linewidth=1)
        ax.grid(True, alpha=0.3)

        # 3. Actual vs Predicted scatter (bottom left)
        ax = axes[1, 0]
        for i, data in enumerate(models_data[:4]):  # Show top 4 only
            ax.scatter(data['actual'], data['predicted'], alpha=0.7,
                      label=data['short_name'], color=colors[i], s=50, edgecolor='white')
        # Perfect forecast line
        all_vals = np.concatenate([d['actual'] for d in models_data] +
                                  [d['predicted'] for d in models_data])
        ax.plot([all_vals.min(), all_vals.max()], [all_vals.min(), all_vals.max()],
               'k--', linewidth=2, alpha=0.7, label='Perfect')
        ax.set_xlabel('Actual Load (MW)', fontsize=10)
        ax.set_ylabel('Predicted Load (MW)', fontsize=10)
        ax.set_title('Actual vs Predicted', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8, loc='lower right')
        ax.grid(True, alpha=0.3)

        # 4. Hourly error profile (bottom right)
        ax = axes[1, 1]
        hours = range(24)
        for i, data in enumerate(models_data[:4]):  # Show top 4 only
            pct_error = np.abs(data['errors'] / (data['actual'] + 1e-10)) * 100
            ax.plot(hours, pct_error, '-o', label=data['short_name'],
                   color=colors[i], linewidth=2, markersize=4, alpha=0.8)
        ax.set_xlabel('Hour of Day', fontsize=10)
        ax.set_ylabel('Absolute % Error', fontsize=10)
        ax.set_title('Hourly Error Profile', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8, loc='upper right')
        ax.set_xticks(range(0, 24, 3))
        ax.set_xticklabels([f'{h}:00' for h in range(0, 24, 3)])
        ax.grid(True, alpha=0.3)

        plt.suptitle(f'Error Analysis - {utility_name.upper()} (Top {top_n} Models)',
                    fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
            print(f"Saved plot to {save_path}")

        plt.close(fig)
        return fig

    def generate_report(self, save_path: Optional[str] = None) -> str:
        """Generate a text report of all results."""
        report = []
        report.append("=" * 60)
        report.append("LLM-BASED LOAD FORECASTING - EVALUATION REPORT")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("=" * 60)

        # Comparison table
        report.append("\n## Model Comparison Table\n")
        df = self.get_comparison_table()
        report.append(df.to_string())

        # Best models
        report.append("\n\n## Best Model per Utility (by MAE)\n")
        best_models = self.get_best_model_per_utility()
        for utility, model in best_models.items():
            report.append(f"  {utility}: {model}")

        # Rankings
        report.append("\n\n## Overall Model Rankings (by average MAE)\n")
        rankings = self.get_model_rankings('mae')
        report.append(rankings.to_string())

        # Summary statistics
        report.append("\n\n## Summary Statistics\n")
        for metric in ['mae', 'mape', 'rmse']:
            report.append(f"\n{metric.upper()}:")
            for model in df['model'].unique():
                model_df = df[df['model'] == model]
                avg = model_df[metric].mean()
                std = model_df[metric].std()
                report.append(f"  {model}: {avg:.2f} ± {std:.2f}")

        report_text = "\n".join(report)

        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Saved report to {save_path}")

        return report_text

    def save_results_json(self, save_path: str):
        """Save all results to JSON file."""
        # Convert numpy arrays to lists
        serializable_results = {}
        for key, result in self.results.items():
            serializable_results[key] = {
                'metrics': result['metrics'],
                'actual': result['actual'],
                'predicted': result['predicted']
            }

        with open(save_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        print(f"Saved results to {save_path}")

    def save_per_utility_results(self):
        """Save separate CSV and reports for each utility.

        Merges with existing results instead of overwriting to preserve
        results from previous runs (e.g., LLM models + foundation models).
        """
        df = self.get_comparison_table()
        utilities = df['utility'].unique()

        for utility in utilities:
            utility_df = df[df['utility'] == utility].copy()

            # Save CSV for this utility - MERGE with existing results
            csv_path = self.results_dir / f'{utility}_results.csv'

            if csv_path.exists():
                # Read existing results
                existing_df = pd.read_csv(csv_path)

                # Combine new and existing results
                combined_df = pd.concat([existing_df, utility_df], ignore_index=True)

                # Remove duplicates (keep latest based on model + eval_type)
                combined_df = combined_df.drop_duplicates(
                    subset=['model', 'eval_type'],
                    keep='last'
                )

                # Sort by MAE
                combined_df = combined_df.sort_values('mae')
                combined_df.to_csv(csv_path, index=False)
                print(f"Merged and saved {csv_path} ({len(combined_df)} entries)")
            else:
                # No existing file, just save
                utility_df = utility_df.sort_values('mae')
                utility_df.to_csv(csv_path, index=False)
                print(f"Saved {csv_path} ({len(utility_df)} entries)")

            # Save detailed report for this utility
            report_path = self.results_dir / f'{utility}_report.txt'
            self._generate_utility_report(utility, utility_df, report_path)

    def _generate_utility_report(self, utility: str, df: pd.DataFrame, save_path: Path):
        """Generate detailed report for a single utility."""
        report = []
        report.append("=" * 70)
        report.append(f"LOAD FORECASTING RESULTS - {utility.upper()}")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("=" * 70)

        # Best model
        best = df.iloc[0]
        report.append(f"\n🏆 BEST MODEL: {best['model']}")
        report.append(f"   MAE:  {best['mae']:.2f}")
        report.append(f"   MAPE: {best['mape']:.2f}%")
        report.append(f"   RMSE: {best['rmse']:.2f}")

        # Model rankings
        report.append("\n" + "-" * 70)
        report.append("MODEL RANKINGS (by MAE)")
        report.append("-" * 70)
        report.append(f"{'Rank':<6} {'Model':<35} {'MAE':>10} {'MAPE':>10} {'RMSE':>10}")
        report.append("-" * 70)

        for rank, (_, row) in enumerate(df.iterrows(), 1):
            report.append(f"{rank:<6} {row['model']:<35} {row['mae']:>10.2f} {row['mape']:>9.2f}% {row['rmse']:>10.2f}")

        # LLM vs Baseline comparison
        report.append("\n" + "-" * 70)
        report.append("LLM vs BASELINE COMPARISON")
        report.append("-" * 70)

        llm_models = df[df['model'].str.contains('-gpt|-claude|-gemini|llmtime|promptcast|cot|fewshot|nl|expert', case=False, na=False)]
        baseline_models = df[~df['model'].str.contains('-gpt|-claude|-gemini|llmtime|promptcast|cot|fewshot|nl|expert', case=False, na=False)]

        if len(llm_models) > 0:
            best_llm = llm_models.iloc[0]
            report.append(f"Best LLM Model: {best_llm['model']} (MAE: {best_llm['mae']:.2f})")

        if len(baseline_models) > 0:
            best_baseline = baseline_models.iloc[0]
            report.append(f"Best Baseline:  {best_baseline['model']} (MAE: {best_baseline['mae']:.2f})")

            if len(llm_models) > 0:
                improvement = ((best_baseline['mae'] - best_llm['mae']) / best_baseline['mae']) * 100
                if improvement > 0:
                    report.append(f"LLM Improvement: {improvement:.1f}% better than baseline")
                else:
                    report.append(f"LLM vs Baseline: {-improvement:.1f}% worse than baseline")

        # Strategy comparison (for LLM models)
        report.append("\n" + "-" * 70)
        report.append("PROMPTING STRATEGY COMPARISON")
        report.append("-" * 70)

        strategies = ['llmtime', 'promptcast', 'cot', 'fewshot', 'nl', 'expert', 'patchinstruct', 'extknowledge']
        for strategy in strategies:
            strategy_models = df[df['model'].str.startswith(strategy, na=False)]
            if len(strategy_models) > 0:
                avg_mae = strategy_models['mae'].mean()
                best_in_strategy = strategy_models.iloc[0]
                report.append(f"{strategy:<15} Avg MAE: {avg_mae:>8.2f} | Best: {best_in_strategy['model']} ({best_in_strategy['mae']:.2f})")

        # Save report
        with open(save_path, 'w') as f:
            f.write('\n'.join(report))
        print(f"Saved {save_path}")

    def get_utility_rankings(self, utility: str) -> pd.DataFrame:
        """Get model rankings for a specific utility."""
        df = self.get_comparison_table()
        utility_df = df[df['utility'] == utility].copy()
        utility_df = utility_df.sort_values('mae')
        utility_df['rank'] = range(1, len(utility_df) + 1)
        return utility_df[['rank', 'model', 'mae', 'mape', 'rmse']]

    def save_comprehensive_comparison(self, save_path: str, eval_type: str = 'walkforward'):
        """
        Save a comprehensive comparison table with Foundation vs LLM separation.
        Uses COMMON METRICS (MAE, MAPE, RMSE) for both model types.

        This creates a well-formatted CSV with:
        - Model type column (Foundation/LLM)
        - Rank within each model type
        - All metrics with consistent formatting

        Args:
            save_path: Path to save the CSV
            eval_type: 'simple' or 'walkforward'
        """
        df = self.get_comparison_table(eval_type=eval_type, include_model_type=True)

        if df.empty:
            print("No results to save")
            return

        # Add rankings within model type
        df['rank_overall'] = df.groupby('utility')['mae'].rank(method='min').astype(int)
        df['rank_in_type'] = df.groupby(['utility', 'model_type'])['mae'].rank(method='min').astype(int)

        # Round metrics for readability
        for col in ['mae', 'mape', 'rmse', 'smape']:
            if col in df.columns:
                df[col] = df[col].round(2)

        if 'r_squared' in df.columns:
            df['r_squared'] = df['r_squared'].round(4)

        if 'inference_time' in df.columns:
            df['inference_time'] = df['inference_time'].round(2)

        # Reorder columns for clarity
        cols = ['rank_overall', 'rank_in_type', 'model_type', 'model', 'utility',
                'mae', 'mape', 'rmse', 'n_points', 'inference_time']
        cols = [c for c in cols if c in df.columns]

        df = df[cols].sort_values(['utility', 'rank_overall'])

        # Save
        df.to_csv(save_path, index=False)
        print(f"Saved comprehensive comparison to {save_path}")

        return df

    def get_summary_by_model_type(self, eval_type: str = 'walkforward') -> pd.DataFrame:
        """
        Get summary statistics comparing Foundation vs LLM models.

        Returns:
            DataFrame with aggregated metrics by model type
        """
        df = self.get_comparison_table(eval_type=eval_type, include_model_type=True)

        if df.empty or 'model_type' not in df.columns:
            return pd.DataFrame()

        summary = df.groupby('model_type').agg({
            'mae': ['mean', 'std', 'min', 'max', 'count'],
            'mape': ['mean', 'std', 'min'],
            'rmse': ['mean', 'std', 'min']
        }).round(2)

        summary.columns = ['_'.join(col).strip() for col in summary.columns.values]
        return summary.reset_index()

    def print_summary_table(self, eval_type: str = 'walkforward'):
        """
        Print a formatted summary table to console.
        Shows Foundation vs LLM comparison with common metrics.
        """
        df = self.get_comparison_table(eval_type=eval_type, include_model_type=True)

        if df.empty:
            print("No results available")
            return

        print("\n" + "=" * 100)
        print(f"COMPREHENSIVE MODEL COMPARISON ({eval_type.upper()} EVALUATION)")
        print("=" * 100)

        # Summary by model type
        summary = self.get_summary_by_model_type(eval_type)
        if not summary.empty:
            print("\n  FOUNDATION vs LLM MODELS (Same Metrics for Fair Comparison):")
            print("  " + "-" * 80)
            print(f"  {'Type':<12} {'Avg MAE':>10} {'Std MAE':>10} {'Best MAE':>10} {'Avg MAPE%':>10} {'Count':>8}")
            print("  " + "-" * 80)
            for _, row in summary.iterrows():
                print(f"  {row['model_type']:<12} {row['mae_mean']:>10.1f} {row['mae_std']:>10.1f} "
                      f"{row['mae_min']:>10.1f} {row['mape_mean']:>10.1f} {int(row['mae_count']):>8}")
            print("  " + "-" * 80)

        # Top 10 Foundation Models
        foundation = df[df['model_type'] == 'Foundation'].nsmallest(10, 'mae')
        if len(foundation) > 0:
            print("\n  TOP 10 FOUNDATION MODELS:")
            print("  " + "-" * 80)
            print(f"  {'Rank':<6} {'Model':<30} {'Utility':<15} {'MAE':>10} {'MAPE%':>10} {'RMSE':>10}")
            print("  " + "-" * 80)
            for rank, (_, row) in enumerate(foundation.iterrows(), 1):
                print(f"  {rank:<6} {row['model']:<30} {row['utility']:<15} "
                      f"{row['mae']:>10.1f} {row['mape']:>10.2f} {row['rmse']:>10.1f}")

        # Top 10 LLM Models
        llm = df[df['model_type'] == 'LLM'].nsmallest(10, 'mae')
        if len(llm) > 0:
            print("\n  TOP 10 LLM-BASED MODELS:")
            print("  " + "-" * 80)
            print(f"  {'Rank':<6} {'Model':<30} {'Utility':<15} {'MAE':>10} {'MAPE%':>10} {'RMSE':>10}")
            print("  " + "-" * 80)
            for rank, (_, row) in enumerate(llm.iterrows(), 1):
                print(f"  {rank:<6} {row['model']:<30} {row['utility']:<15} "
                      f"{row['mae']:>10.1f} {row['mape']:>10.2f} {row['rmse']:>10.1f}")

        print("\n" + "=" * 100)


def main():
    """Test the evaluation module."""
    # Create sample data
    np.random.seed(42)

    actual = np.array([10000 + 2000 * np.sin(2 * np.pi * i / 24) for i in range(24)])

    # Simulated predictions from different models
    predictions = {
        'Chronos': actual + np.random.randn(24) * 200,
        'LLMTime': actual + np.random.randn(24) * 300,
        'SARIMA': actual + np.random.randn(24) * 250,
        'Prophet': actual + np.random.randn(24) * 280
    }

    # Evaluate
    evaluator = ForecastEvaluator()

    for model_name, pred in predictions.items():
        metrics = evaluator.evaluate_model(
            model_name=model_name,
            actual=actual,
            predicted=pred,
            utility_name='Utility_1'
        )
        print(f"\n{model_name}:")
        print(f"  MAE: {metrics['mae']:.2f}")
        print(f"  MAPE: {metrics['mape']:.2f}%")
        print(f"  RMSE: {metrics['rmse']:.2f}")

    # Generate comparison
    print("\n" + "="*50)
    print("COMPARISON TABLE")
    print("="*50)
    print(evaluator.get_comparison_table())

    # Generate report
    print("\n" + evaluator.generate_report())


if __name__ == "__main__":
    main()
