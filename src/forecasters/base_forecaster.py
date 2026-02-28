"""
Base Forecaster Class

Abstract base class for all forecasting models.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from datetime import datetime
import json
import pickle
from pathlib import Path


class BaseForecaster(ABC):
    """Abstract base class for all forecasters."""

    def __init__(self, name: str, model_type: str):
        """
        Initialize the forecaster.

        Args:
            name: Human-readable name of the forecaster
            model_type: Type of model ('llm', 'foundation', 'statistical')
        """
        self.name = name
        self.model_type = model_type
        self.model = None
        self.is_fitted = False
        self.training_time: Optional[float] = None
        self.inference_time: Optional[float] = None

    @abstractmethod
    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'BaseForecaster':
        """
        Fit the model on training data.

        Args:
            train_data: DataFrame with 'timestamp' and 'load' columns

        Returns:
            self
        """
        pass

    @abstractmethod
    def predict(
        self,
        context: pd.DataFrame,
        horizon: int = 24
    ) -> np.ndarray:
        """
        Generate predictions for the specified horizon.

        Args:
            context: Historical data for context
            horizon: Number of hours to forecast

        Returns:
            Array of predictions
        """
        pass

    def get_model_info(self) -> Dict[str, Any]:
        """Return model metadata."""
        return {
            'name': self.name,
            'model_type': self.model_type,
            'is_fitted': self.is_fitted,
            'training_time': self.training_time,
            'inference_time': self.inference_time
        }

    def get_config(self) -> Dict[str, Any]:
        """
        Get model configuration for saving/recreating the model.
        Override in subclasses to include specific parameters.
        """
        return {
            'name': self.name,
            'model_type': self.model_type,
            'class': self.__class__.__name__
        }

    def save_config(self, path: str):
        """Save model configuration to JSON file."""
        config = self.get_config()
        config['saved_at'] = datetime.now().isoformat()
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"Saved model config to {path}")

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', fitted={self.is_fitted})"


class BestModelRegistry:
    """
    Registry for tracking and saving the best performing models.

    This class handles:
    - Tracking the best model per utility
    - Tracking the best model overall
    - Saving model configurations and predictions
    - Loading saved configurations for inference
    """

    def __init__(self, results_dir: str = "results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        self.best_models: Dict[str, Dict[str, Any]] = {}  # utility -> best model info
        self.best_overall: Optional[Dict[str, Any]] = None

    def register_result(
        self,
        model_name: str,
        utility_name: str,
        metrics: Dict[str, float],
        predictions: np.ndarray,
        actuals: np.ndarray,
        model_config: Dict[str, Any],
        eval_type: str = 'walkforward'
    ):
        """
        Register a model's results. Updates best model if this one is better.

        Args:
            model_name: Name of the model
            utility_name: Name of the utility
            metrics: Dictionary with mae, mape, rmse
            predictions: Array of predictions
            actuals: Array of actual values
            model_config: Model configuration dict
            eval_type: 'simple' or 'walkforward'
        """
        result = {
            'model_name': model_name,
            'utility_name': utility_name,
            'metrics': metrics,
            'predictions': predictions.tolist(),
            'actuals': actuals.tolist(),
            'model_config': model_config,
            'eval_type': eval_type,
            'registered_at': datetime.now().isoformat()
        }

        # Check if this is the best for this utility
        if utility_name not in self.best_models:
            self.best_models[utility_name] = result
        elif metrics['mae'] < self.best_models[utility_name]['metrics']['mae']:
            self.best_models[utility_name] = result

        # Check if this is the best overall
        if self.best_overall is None:
            self.best_overall = result
        elif metrics['mae'] < self.best_overall['metrics']['mae']:
            self.best_overall = result

    def save_best_models(self):
        """Save best model configurations and predictions for each utility."""

        # Save best model per utility
        for utility_name, result in self.best_models.items():
            # Save configuration
            config_path = self.results_dir / f'{utility_name}_best_model_config.json'
            config = {
                'utility': utility_name,
                'model_name': result['model_name'],
                'model_config': result['model_config'],
                'metrics': result['metrics'],
                'eval_type': result['eval_type'],
                'saved_at': datetime.now().isoformat()
            }
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)

            # Save predictions
            predictions_path = self.results_dir / f'{utility_name}_best_predictions.csv'
            pred_df = pd.DataFrame({
                'actual': result['actuals'],
                'predicted': result['predictions'],
                'error': np.array(result['actuals']) - np.array(result['predictions'])
            })
            pred_df.to_csv(predictions_path, index=False)

            print(f"  Saved best model for {utility_name}: {result['model_name']} (MAE: {result['metrics']['mae']:.2f})")

        # Save best overall model
        if self.best_overall:
            config_path = self.results_dir / 'best_model_overall_config.json'
            config = {
                'model_name': self.best_overall['model_name'],
                'utility': self.best_overall['utility_name'],
                'model_config': self.best_overall['model_config'],
                'metrics': self.best_overall['metrics'],
                'eval_type': self.best_overall['eval_type'],
                'saved_at': datetime.now().isoformat()
            }
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
            print(f"  Saved best overall model: {self.best_overall['model_name']} (MAE: {self.best_overall['metrics']['mae']:.2f})")

        # Save summary
        summary_path = self.results_dir / 'best_models_summary.json'
        summary = {
            'best_per_utility': {
                util: {
                    'model': res['model_name'],
                    'mae': res['metrics']['mae'],
                    'mape': res['metrics']['mape'],
                    'rmse': res['metrics']['rmse']
                }
                for util, res in self.best_models.items()
            },
            'best_overall': {
                'model': self.best_overall['model_name'],
                'utility': self.best_overall['utility_name'],
                'mae': self.best_overall['metrics']['mae'],
                'mape': self.best_overall['metrics']['mape'],
                'rmse': self.best_overall['metrics']['rmse']
            } if self.best_overall else None,
            'saved_at': datetime.now().isoformat()
        }
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

    def get_best_for_utility(self, utility_name: str) -> Optional[Dict[str, Any]]:
        """Get the best model configuration for a specific utility."""
        return self.best_models.get(utility_name)

    def get_best_overall(self) -> Optional[Dict[str, Any]]:
        """Get the best overall model configuration."""
        return self.best_overall

    @staticmethod
    def load_best_model_config(results_dir: str, utility_name: str = None) -> Dict[str, Any]:
        """
        Load a saved best model configuration.

        Args:
            results_dir: Directory containing saved configs
            utility_name: Specific utility (None for overall best)

        Returns:
            Model configuration dictionary
        """
        results_path = Path(results_dir)

        if utility_name:
            config_path = results_path / f'{utility_name}_best_model_config.json'
        else:
            config_path = results_path / 'best_model_overall_config.json'

        if not config_path.exists():
            raise FileNotFoundError(f"No saved model config found at {config_path}")

        with open(config_path, 'r') as f:
            return json.load(f)
