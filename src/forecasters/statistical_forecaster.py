"""
Statistical Baseline Forecasters

Implements traditional statistical models for comparison:
- SARIMA (Seasonal ARIMA)
- Prophet (Facebook's forecasting tool)
- Naive baselines

These serve as baselines to compare LLM-based approaches against.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict
import time
import warnings
warnings.filterwarnings('ignore')

from .base_forecaster import BaseForecaster


class SARIMAForecaster(BaseForecaster):
    """
    SARIMA (Seasonal AutoRegressive Integrated Moving Average) forecaster.

    A classical statistical approach that captures both non-seasonal
    and seasonal patterns in time series data.
    """

    def __init__(
        self,
        order: Tuple[int, int, int] = (2, 1, 2),
        seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 24),
        auto_order: bool = True,
        max_iter: int = 100
    ):
        """
        Initialize SARIMA forecaster.

        Args:
            order: (p, d, q) - Non-seasonal AR, differencing, and MA orders
            seasonal_order: (P, D, Q, s) - Seasonal AR, differencing, MA, and period
            auto_order: Whether to automatically determine orders
            max_iter: Maximum iterations for optimization
        """
        super().__init__(
            name="SARIMA",
            model_type="statistical"
        )

        self.order = order
        self.seasonal_order = seasonal_order
        self.auto_order = auto_order
        self.max_iter = max_iter
        self.fitted_model = None

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'SARIMAForecaster':
        """
        Fit SARIMA model on training data.

        Args:
            train_data: DataFrame with 'timestamp' and 'load' columns

        Returns:
            self
        """
        start_time = time.time()

        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            import pmdarima as pm

            values = train_data['load'].values

            if self.auto_order:
                print("Auto-fitting SARIMA (this may take a while)...")

                # Use auto_arima to find best parameters
                # Limit search space for speed
                auto_model = pm.auto_arima(
                    values,
                    start_p=1, max_p=3,
                    start_q=1, max_q=3,
                    d=1, max_d=2,
                    start_P=1, max_P=2,
                    start_Q=1, max_Q=2,
                    D=1, max_D=1,
                    m=24,  # Hourly seasonality (daily period)
                    seasonal=True,
                    stepwise=True,
                    suppress_warnings=True,
                    error_action='ignore',
                    max_iter=self.max_iter,
                    n_jobs=-1
                )

                self.order = auto_model.order
                self.seasonal_order = auto_model.seasonal_order
                self.fitted_model = auto_model

                print(f"Best SARIMA order: {self.order}, seasonal: {self.seasonal_order}")

            else:
                # Fit with specified orders
                model = SARIMAX(
                    values,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
                self.fitted_model = model.fit(disp=False, maxiter=self.max_iter)

            self.is_fitted = True
            self.training_time = time.time() - start_time
            print(f"SARIMA fitted in {self.training_time:.2f}s")

        except ImportError as e:
            print(f"Import error: {e}")
            print("Install with: pip install statsmodels pmdarima")
            raise

        return self

    def predict(
        self,
        context: pd.DataFrame,
        horizon: int = 24
    ) -> np.ndarray:
        """
        Generate forecasts using fitted SARIMA model.

        Args:
            context: Historical data (not used, model already has data)
            horizon: Number of steps to forecast

        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        start_time = time.time()

        try:
            if hasattr(self.fitted_model, 'predict'):
                # pmdarima model
                forecast = self.fitted_model.predict(n_periods=horizon)
            else:
                # statsmodels model
                forecast = self.fitted_model.forecast(steps=horizon)

            self.inference_time = time.time() - start_time
            return np.array(forecast)

        except Exception as e:
            print(f"SARIMA prediction error: {e}")
            # Fallback to last values
            return context['load'].values[-horizon:]

    def predict_with_intervals(
        self,
        context: pd.DataFrame,
        horizon: int = 24,
        alpha: float = 0.05
    ) -> Dict:
        """Generate forecasts with confidence intervals."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        if hasattr(self.fitted_model, 'predict'):
            # pmdarima model
            forecast, conf_int = self.fitted_model.predict(
                n_periods=horizon,
                return_conf_int=True,
                alpha=alpha
            )
            return {
                'mean': forecast,
                'lower': conf_int[:, 0],
                'upper': conf_int[:, 1]
            }
        else:
            # statsmodels model
            forecast_obj = self.fitted_model.get_forecast(steps=horizon)
            conf_int = forecast_obj.conf_int(alpha=alpha)
            return {
                'mean': forecast_obj.predicted_mean,
                'lower': conf_int.iloc[:, 0].values,
                'upper': conf_int.iloc[:, 1].values
            }


class ProphetForecaster(BaseForecaster):
    """
    Facebook Prophet forecaster.

    Prophet is designed for business forecasting with:
    - Strong seasonal effects
    - Historical trend changes
    - Missing data handling
    """

    def __init__(
        self,
        yearly_seasonality: bool = False,
        weekly_seasonality: bool = True,
        daily_seasonality: bool = True,
        changepoint_prior_scale: float = 0.05,
        seasonality_prior_scale: float = 10.0
    ):
        """
        Initialize Prophet forecaster.

        Args:
            yearly_seasonality: Include yearly seasonality
            weekly_seasonality: Include weekly seasonality
            daily_seasonality: Include daily seasonality
            changepoint_prior_scale: Flexibility of trend changepoints
            seasonality_prior_scale: Flexibility of seasonality
        """
        super().__init__(
            name="Prophet",
            model_type="statistical"
        )

        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        self.prophet_model = None

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'ProphetForecaster':
        """
        Fit Prophet model on training data.

        Args:
            train_data: DataFrame with 'timestamp' and 'load' columns

        Returns:
            self
        """
        start_time = time.time()

        try:
            from prophet import Prophet

            # Prepare data in Prophet format
            df = train_data[['timestamp', 'load']].copy()
            df.columns = ['ds', 'y']

            # Initialize Prophet
            self.prophet_model = Prophet(
                yearly_seasonality=self.yearly_seasonality,
                weekly_seasonality=self.weekly_seasonality,
                daily_seasonality=self.daily_seasonality,
                changepoint_prior_scale=self.changepoint_prior_scale,
                seasonality_prior_scale=self.seasonality_prior_scale
            )

            # Add hourly seasonality for better load forecasting
            self.prophet_model.add_seasonality(
                name='hourly',
                period=1,  # 1 day
                fourier_order=8
            )

            # Fit model
            self.prophet_model.fit(df)

            self.is_fitted = True
            self.training_time = time.time() - start_time
            print(f"Prophet fitted in {self.training_time:.2f}s")

        except ImportError:
            print("Prophet not installed. Install with: pip install prophet")
            raise

        return self

    def predict(
        self,
        context: pd.DataFrame,
        horizon: int = 24
    ) -> np.ndarray:
        """
        Generate forecasts using Prophet.

        Args:
            context: Historical data with timestamps
            horizon: Number of hours to forecast

        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        start_time = time.time()

        # Create future dataframe
        last_timestamp = context['timestamp'].max()
        future_dates = pd.date_range(
            start=last_timestamp + pd.Timedelta(hours=1),
            periods=horizon,
            freq='H'
        )

        future = pd.DataFrame({'ds': future_dates})

        # Generate forecast
        forecast = self.prophet_model.predict(future)

        self.inference_time = time.time() - start_time

        return forecast['yhat'].values

    def predict_with_intervals(
        self,
        context: pd.DataFrame,
        horizon: int = 24
    ) -> Dict:
        """Generate forecasts with prediction intervals."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        last_timestamp = context['timestamp'].max()
        future_dates = pd.date_range(
            start=last_timestamp + pd.Timedelta(hours=1),
            periods=horizon,
            freq='H'
        )

        future = pd.DataFrame({'ds': future_dates})
        forecast = self.prophet_model.predict(future)

        return {
            'mean': forecast['yhat'].values,
            'lower': forecast['yhat_lower'].values,
            'upper': forecast['yhat_upper'].values
        }


class NaiveForecaster(BaseForecaster):
    """
    Naive baseline forecasters.

    Includes:
    - Last value (persistence)
    - Seasonal naive (same hour last week)
    - Mean forecast
    """

    def __init__(self, method: str = 'seasonal'):
        """
        Initialize naive forecaster.

        Args:
            method: One of 'last', 'seasonal', 'mean'
        """
        super().__init__(
            name=f"Naive-{method}",
            model_type="baseline"
        )

        self.method = method
        self.historical_values = None
        self.mean_value = None

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'NaiveForecaster':
        """Store historical data for naive forecasting."""
        start_time = time.time()

        self.historical_values = train_data['load'].values
        self.mean_value = np.mean(self.historical_values)

        self.is_fitted = True
        self.training_time = time.time() - start_time

        return self

    def predict(
        self,
        context: pd.DataFrame,
        horizon: int = 24
    ) -> np.ndarray:
        """Generate naive forecasts."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        start_time = time.time()
        values = context['load'].values

        if self.method == 'last':
            # Repeat last value
            forecast = np.full(horizon, values[-1])

        elif self.method == 'seasonal':
            # Same hour from last week (168 hours ago)
            if len(values) >= 168:
                forecast = values[-168:-168+horizon]
            elif len(values) >= 24:
                # Same hour from yesterday
                forecast = values[-24:-24+horizon]
            else:
                forecast = np.full(horizon, self.mean_value)

        elif self.method == 'mean':
            forecast = np.full(horizon, self.mean_value)

        else:
            forecast = np.full(horizon, self.mean_value)

        self.inference_time = time.time() - start_time

        # Ensure correct length
        if len(forecast) < horizon:
            forecast = np.concatenate([forecast, np.full(horizon - len(forecast), self.mean_value)])

        return forecast[:horizon]


def main():
    """Test statistical forecasters."""
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', periods=720, freq='H')  # 30 days
    load = 10000 + 2000 * np.sin(2 * np.pi * np.arange(720) / 24) + np.random.randn(720) * 500

    data = pd.DataFrame({
        'timestamp': dates,
        'load': load
    })

    train = data.iloc[:-24]
    test = data.iloc[-24:]

    # Test SARIMA
    print("Testing SARIMA...")
    sarima = SARIMAForecaster(auto_order=False)
    sarima.fit(train)
    sarima_pred = sarima.predict(train, horizon=24)
    print(f"SARIMA predictions: {sarima_pred[:5]}")

    # Test Prophet
    print("\nTesting Prophet...")
    prophet = ProphetForecaster()
    prophet.fit(train)
    prophet_pred = prophet.predict(train, horizon=24)
    print(f"Prophet predictions: {prophet_pred[:5]}")

    # Test Naive
    print("\nTesting Naive baselines...")
    for method in ['last', 'seasonal', 'mean']:
        naive = NaiveForecaster(method=method)
        naive.fit(train)
        pred = naive.predict(train, horizon=24)
        print(f"Naive-{method}: {pred[:5]}")


if __name__ == "__main__":
    main()
