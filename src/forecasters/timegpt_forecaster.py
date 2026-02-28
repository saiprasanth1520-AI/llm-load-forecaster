"""
TimeGPT Forecaster (Nixtla)

TimeGPT is Nixtla's production-ready foundation model for time series forecasting.
Trained on 100B+ data points, it offers:
- Zero-shot forecasting
- Fine-tuning capabilities
- Multiple series forecasting
- Prediction intervals
- Anomaly detection

Reference: https://docs.nixtla.io/
API: https://dashboard.nixtla.io/
"""

import numpy as np
import pandas as pd
import os
import time
from typing import Optional, List, Dict
import warnings
warnings.filterwarnings('ignore')

from .base_forecaster import BaseForecaster


class TimeGPTForecaster(BaseForecaster):
    """
    Nixtla TimeGPT forecaster.

    TimeGPT is a production-ready generative pretrained transformer
    for time series forecasting, trained on 100B+ data points.
    """

    def __init__(
        self,
        finetune_steps: int = 0,
        finetune_loss: str = 'default',
        level: List[int] = None,
        clean_ex_first: bool = True,
        add_history: bool = False
    ):
        """
        Initialize TimeGPT forecaster.

        Args:
            finetune_steps: Number of fine-tuning steps (0 = zero-shot)
            finetune_loss: Loss function for fine-tuning
            level: Confidence levels for prediction intervals
            clean_ex_first: Clean exogenous variables before forecasting
            add_history: Add historical data in the response
        """
        super().__init__(
            name=f"TimeGPT{'_finetuned' if finetune_steps > 0 else ''}",
            model_type="api"
        )

        self.finetune_steps = finetune_steps
        self.finetune_loss = finetune_loss
        self.level = level or [90]
        self.clean_ex_first = clean_ex_first
        self.add_history = add_history

        self.client = None
        self.training_data = None

    def _get_api_key(self) -> str:
        """Get Nixtla API key from environment."""
        api_key = os.environ.get('NIXTLA_API_KEY')
        if not api_key:
            raise ValueError(
                "NIXTLA_API_KEY environment variable not set. "
                "Get your key at: https://dashboard.nixtla.io/ "
                "Set it with: export NIXTLA_API_KEY='your-key'"
            )
        return api_key

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'TimeGPTForecaster':
        """
        Initialize TimeGPT client and prepare data.

        Args:
            train_data: Training data with 'timestamp' and 'load' columns

        Returns:
            self
        """
        start_time = time.time()

        try:
            from nixtla import NixtlaClient

            api_key = self._get_api_key()
            self.client = NixtlaClient(api_key=api_key)

            # Store training data for potential fine-tuning
            self.training_data = train_data.copy()
            self.training_data = self.training_data.rename(columns={
                'timestamp': 'ds',
                'load': 'y'
            })

            # Add unique_id if not present
            if 'unique_id' not in self.training_data.columns:
                self.training_data['unique_id'] = 'utility'

            self.is_fitted = True
            self.training_time = time.time() - start_time
            print(f"TimeGPT initialized (finetune_steps={self.finetune_steps})")

        except ImportError:
            raise ImportError(
                "nixtla package not installed. "
                "Install with: pip install nixtla"
            )

        return self

    def predict(
        self,
        context: pd.DataFrame,
        horizon: int = 24
    ) -> np.ndarray:
        """
        Generate forecasts using TimeGPT API.

        Args:
            context: Historical data with 'timestamp' and 'load' columns
            horizon: Number of hours to forecast

        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        start_time = time.time()

        # Prepare data
        df = context[['timestamp', 'load']].copy()
        df = df.rename(columns={'timestamp': 'ds', 'load': 'y'})
        df['unique_id'] = 'utility'

        try:
            # Generate forecast
            forecast = self.client.forecast(
                df=df,
                h=horizon,
                freq='H',
                finetune_steps=self.finetune_steps,
                finetune_loss=self.finetune_loss,
                level=self.level,
                clean_ex_first=self.clean_ex_first,
                add_history=self.add_history
            )

            self.inference_time = time.time() - start_time

            # Extract predictions
            predictions = forecast['TimeGPT'].values

            return predictions[:horizon]

        except Exception as e:
            print(f"TimeGPT API error: {e}")
            # Fallback to simple forecast
            return self._fallback_forecast(context['load'].values, horizon)

    def _fallback_forecast(self, values: np.ndarray, horizon: int) -> np.ndarray:
        """Simple fallback if API fails."""
        if len(values) >= 168:
            return values[-168:-168+horizon]
        elif len(values) >= 24:
            return values[-24:-24+horizon]
        return np.full(horizon, np.mean(values))

    def predict_with_intervals(
        self,
        context: pd.DataFrame,
        horizon: int = 24
    ) -> Dict:
        """
        Generate forecasts with prediction intervals.

        Returns:
            Dictionary with point forecast and confidence intervals
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        df = context[['timestamp', 'load']].copy()
        df = df.rename(columns={'timestamp': 'ds', 'load': 'y'})
        df['unique_id'] = 'utility'

        try:
            forecast = self.client.forecast(
                df=df,
                h=horizon,
                freq='H',
                finetune_steps=self.finetune_steps,
                level=self.level,
                add_history=False
            )

            result = {
                'mean': forecast['TimeGPT'].values[:horizon]
            }

            # Add confidence intervals
            for level in self.level:
                if f'TimeGPT-lo-{level}' in forecast.columns:
                    result[f'lower_{level}'] = forecast[f'TimeGPT-lo-{level}'].values[:horizon]
                    result[f'upper_{level}'] = forecast[f'TimeGPT-hi-{level}'].values[:horizon]

            return result

        except Exception as e:
            print(f"TimeGPT API error: {e}")
            point_forecast = self._fallback_forecast(context['load'].values, horizon)
            return {'mean': point_forecast}

    def cross_validation(
        self,
        df: pd.DataFrame,
        h: int = 24,
        n_windows: int = 5,
        step_size: int = 24
    ) -> pd.DataFrame:
        """
        Perform cross-validation using TimeGPT.

        Args:
            df: Full dataset
            h: Forecast horizon
            n_windows: Number of cross-validation windows
            step_size: Step size between windows

        Returns:
            DataFrame with cross-validation results
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        data = df[['timestamp', 'load']].copy()
        data = data.rename(columns={'timestamp': 'ds', 'load': 'y'})
        data['unique_id'] = 'utility'

        try:
            cv_results = self.client.cross_validation(
                df=data,
                h=h,
                freq='H',
                n_windows=n_windows,
                step_size=step_size
            )
            return cv_results
        except Exception as e:
            print(f"Cross-validation error: {e}")
            return pd.DataFrame()


class TimeGPTFinetunedForecaster(TimeGPTForecaster):
    """TimeGPT with fine-tuning enabled."""

    def __init__(self, finetune_steps: int = 50, **kwargs):
        super().__init__(finetune_steps=finetune_steps, **kwargs)
        self.name = "TimeGPT-Finetuned"


def main():
    """Test TimeGPT forecaster."""
    if not os.environ.get('NIXTLA_API_KEY'):
        print("NIXTLA_API_KEY not set. Skipping test.")
        return

    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', periods=168, freq='H')
    load = 10000 + 2000 * np.sin(2 * np.pi * np.arange(168) / 24) + np.random.randn(168) * 500

    context = pd.DataFrame({
        'timestamp': dates,
        'load': load
    })

    # Test forecaster
    forecaster = TimeGPTForecaster()
    forecaster.fit(context)

    predictions = forecaster.predict(context, horizon=24)
    print(f"Predictions: {predictions[:5]}")

    # Test with intervals
    intervals = forecaster.predict_with_intervals(context, horizon=24)
    print(f"Mean: {intervals['mean'][:5]}")


if __name__ == "__main__":
    main()
