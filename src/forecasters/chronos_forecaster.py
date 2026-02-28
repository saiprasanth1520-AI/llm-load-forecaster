"""
Amazon Chronos Forecaster

Uses Amazon's Chronos foundation model for time series forecasting.
Chronos is a family of pretrained time series models based on language model architectures.
It converts continuous time series into discrete tokens via scaling and quantization.

Reference: https://github.com/amazon-science/chronos-forecasting
"""

import numpy as np
import pandas as pd
import torch
from typing import Optional, List
import time
import warnings
warnings.filterwarnings('ignore')

from .base_forecaster import BaseForecaster


class ChronosForecaster(BaseForecaster):
    """
    Amazon Chronos foundation model forecaster.

    Chronos models are pretrained on a large corpus of time series data
    and can perform zero-shot forecasting without fine-tuning.
    """

    # Available model sizes
    MODEL_SIZES = {
        'tiny': 'amazon/chronos-t5-tiny',      # 8M params
        'mini': 'amazon/chronos-t5-mini',      # 20M params
        'small': 'amazon/chronos-t5-small',    # 46M params
        'base': 'amazon/chronos-t5-base',      # 200M params
        'large': 'amazon/chronos-t5-large',    # 710M params
    }

    def __init__(
        self,
        model_size: str = 'small',
        device: str = 'auto',
        num_samples: int = 20,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0
    ):
        """
        Initialize Chronos forecaster.

        Args:
            model_size: One of 'tiny', 'mini', 'small', 'base', 'large'
            device: Device to run on ('auto', 'cpu', 'cuda', 'mps')
            num_samples: Number of sample paths for probabilistic forecast
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Top-p (nucleus) sampling parameter
        """
        super().__init__(
            name=f"Chronos-{model_size}",
            model_type="foundation"
        )

        self.model_size = model_size
        self.model_id = self.MODEL_SIZES.get(model_size, self.MODEL_SIZES['small'])
        self.num_samples = num_samples
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p

        # Determine device
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = 'cuda'
            elif torch.backends.mps.is_available():
                self.device = 'mps'
            else:
                self.device = 'cpu'
        else:
            self.device = device

        self.pipeline = None

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'ChronosForecaster':
        """
        Load the Chronos model. No actual fitting needed for zero-shot model.

        Args:
            train_data: Training data (used for validation only)

        Returns:
            self
        """
        start_time = time.time()

        try:
            from chronos import ChronosPipeline

            print(f"Loading Chronos model: {self.model_id}")
            print(f"Device: {self.device}")

            # Load the pipeline
            self.pipeline = ChronosPipeline.from_pretrained(
                self.model_id,
                device_map=self.device,
                torch_dtype=torch.float32 if self.device == 'cpu' else torch.bfloat16
            )

            self.is_fitted = True
            self.training_time = time.time() - start_time
            print(f"Model loaded in {self.training_time:.2f}s")

        except ImportError:
            raise ImportError(
                "chronos-forecasting not installed. "
                "Install with: pip install chronos-forecasting"
            )
        except Exception as e:
            print(f"Error loading Chronos model: {e}")
            raise

        return self

    def predict(
        self,
        context: pd.DataFrame,
        horizon: int = 24,
        return_samples: bool = False
    ) -> np.ndarray:
        """
        Generate forecasts using Chronos.

        Args:
            context: Historical data with 'load' column
            horizon: Number of steps to forecast
            return_samples: If True, return all sample paths

        Returns:
            Array of point predictions (median of samples)
            or all samples if return_samples=True
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        start_time = time.time()

        # Prepare context tensor
        context_values = context['load'].values.astype(np.float32)
        context_tensor = torch.tensor(context_values).unsqueeze(0)

        # Generate forecasts
        with torch.no_grad():
            forecast = self.pipeline.predict(
                context_tensor,
                prediction_length=horizon,
                num_samples=self.num_samples,
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p
            )

        self.inference_time = time.time() - start_time

        # forecast shape: (1, num_samples, horizon)
        forecast_np = forecast.numpy()[0]  # (num_samples, horizon)

        if return_samples:
            return forecast_np

        # Return median as point forecast
        return np.median(forecast_np, axis=0)

    def predict_with_intervals(
        self,
        context: pd.DataFrame,
        horizon: int = 24,
        confidence_levels: List[float] = [0.5, 0.9]
    ) -> dict:
        """
        Generate forecasts with prediction intervals.

        Args:
            context: Historical data
            horizon: Number of steps to forecast
            confidence_levels: Confidence levels for intervals

        Returns:
            Dictionary with 'median', 'mean', and interval bounds
        """
        samples = self.predict(context, horizon, return_samples=True)

        result = {
            'median': np.median(samples, axis=0),
            'mean': np.mean(samples, axis=0),
            'std': np.std(samples, axis=0)
        }

        for level in confidence_levels:
            lower_q = (1 - level) / 2
            upper_q = 1 - lower_q
            result[f'lower_{int(level*100)}'] = np.quantile(samples, lower_q, axis=0)
            result[f'upper_{int(level*100)}'] = np.quantile(samples, upper_q, axis=0)

        return result


def main():
    """Test the Chronos forecaster."""
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', periods=168, freq='H')
    load = 10000 + 2000 * np.sin(2 * np.pi * np.arange(168) / 24) + np.random.randn(168) * 500

    context = pd.DataFrame({
        'timestamp': dates,
        'load': load
    })

    # Test forecaster
    forecaster = ChronosForecaster(model_size='tiny')
    forecaster.fit(context)

    predictions = forecaster.predict(context, horizon=24)
    print(f"Predictions shape: {predictions.shape}")
    print(f"Predictions: {predictions[:5]}")

    # Test with intervals
    intervals = forecaster.predict_with_intervals(context, horizon=24)
    print(f"Median: {intervals['median'][:5]}")
    print(f"90% CI: [{intervals['lower_90'][:5]}, {intervals['upper_90'][:5]}]")


if __name__ == "__main__":
    main()
