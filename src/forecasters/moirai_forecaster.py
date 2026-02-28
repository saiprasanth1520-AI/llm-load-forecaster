"""
Moirai Forecaster

Uses Salesforce's Moirai foundation model for time series forecasting.
Moirai is a universal forecasting transformer that supports:
- Multiple frequencies
- Multiple variates
- Zero-shot forecasting

Reference: https://github.com/SalesforceAIResearch/uni2ts
"""

import numpy as np
import pandas as pd
import torch
from typing import Optional, List, Dict
import time
import warnings
warnings.filterwarnings('ignore')

from .base_forecaster import BaseForecaster


class MoiraiForecaster(BaseForecaster):
    """
    Salesforce Moirai foundation model forecaster.

    Moirai supports zero-shot forecasting across different domains
    and frequencies without fine-tuning.
    """

    MODEL_SIZES = {
        'small': 'Salesforce/moirai-1.0-R-small',
        'base': 'Salesforce/moirai-1.0-R-base',
        'large': 'Salesforce/moirai-1.0-R-large',
    }

    def __init__(
        self,
        model_size: str = 'small',
        device: str = 'auto',
        num_samples: int = 100,
        context_length: int = 512,
        patch_size: int = 32
    ):
        """
        Initialize Moirai forecaster.

        Args:
            model_size: One of 'small', 'base', 'large'
            device: Device to run on ('auto', 'cpu', 'cuda', 'mps')
            num_samples: Number of sample paths for probabilistic forecast
            context_length: Maximum context length
            patch_size: Patch size for the model
        """
        super().__init__(
            name=f"Moirai-{model_size}",
            model_type="foundation"
        )

        self.model_size = model_size
        self.model_id = self.MODEL_SIZES.get(model_size, self.MODEL_SIZES['small'])
        self.num_samples = num_samples
        self.context_length = context_length
        self.patch_size = patch_size

        # Determine device
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)

        self.model = None
        self.pipeline = None

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'MoiraiForecaster':
        """
        Load the Moirai model. No actual fitting needed for zero-shot model.

        Args:
            train_data: Training data (used for validation only)

        Returns:
            self
        """
        start_time = time.time()

        try:
            print(f"Loading Moirai model: {self.model_id}")
            print(f"Device: {self.device}")

            # Try Moirai 1.0 API first (MoiraiForecast + MoiraiModule)
            try:
                from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

                # Load using from_pretrained (new API - no ckpt download needed)
                module = MoiraiModule.from_pretrained(self.model_id)

                self.model = MoiraiForecast(
                    module=module,
                    prediction_length=24,
                    context_length=self.context_length,
                    patch_size=self.patch_size if self.patch_size != 'auto' else 32,
                    num_samples=self.num_samples,
                    target_dim=1,
                    feat_dynamic_real_dim=0,
                    past_feat_dynamic_real_dim=0,
                )

                # Create predictor for inference
                self.predictor = self.model.create_predictor(batch_size=32)

                self.is_fitted = True
                self.training_time = time.time() - start_time
                print(f"Moirai 1.0 loaded in {self.training_time:.2f}s")
                return self

            except (ImportError, Exception) as e1:
                print(f"Moirai 1.0 API failed: {e1}")

                # Try Moirai 2.0 API
                try:
                    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

                    # Update model ID to 2.0 version
                    model_id_v2 = self.model_id.replace("moirai-1.0", "moirai-2.0")

                    module = Moirai2Module.from_pretrained(model_id_v2)

                    self.model = Moirai2Forecast(
                        module=module,
                        prediction_length=24,
                        context_length=self.context_length,
                        target_dim=1,
                        feat_dynamic_real_dim=0,
                        past_feat_dynamic_real_dim=0,
                    )

                    # Create predictor for inference
                    self.predictor = self.model.create_predictor(batch_size=32)

                    self.is_fitted = True
                    self.training_time = time.time() - start_time
                    print(f"Moirai 2.0 loaded in {self.training_time:.2f}s")
                    return self

                except (ImportError, Exception) as e2:
                    print(f"Moirai 2.0 API failed: {e2}")
                    raise e2

        except ImportError:
            print("Warning: uni2ts not installed. Using fallback.")
            self._setup_fallback(train_data)
        except Exception as e:
            print(f"Error loading Moirai model: {e}")
            self._setup_fallback(train_data)

        return self

    def _setup_fallback(self, train_data: pd.DataFrame):
        """Setup fallback when Moirai is not available."""
        self.model = None
        self.is_fitted = True
        self.training_time = 0
        self._fallback_data = train_data['load'].values
        self._fallback_mean = np.mean(self._fallback_data)
        # Compute hourly pattern for better fallback
        self._hourly_pattern = np.array([
            np.mean(self._fallback_data[i::24]) for i in range(24)
        ])
        print("Moirai fallback mode enabled (using seasonal naive)")

    def predict(
        self,
        context: pd.DataFrame,
        horizon: int = 24,
        return_samples: bool = False
    ) -> np.ndarray:
        """
        Generate forecasts using Moirai.

        Args:
            context: Historical data with 'load' column
            horizon: Number of steps to forecast
            return_samples: If True, return all sample paths

        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        start_time = time.time()

        context_values = context['load'].values.astype(np.float32)

        try:
            if self.model is not None and hasattr(self, 'predictor') and self.predictor is not None:
                # Use the actual Moirai model with predictor
                from gluonts.dataset.common import ListDataset

                # Create GluonTS dataset
                dataset = ListDataset(
                    [{"target": context_values, "start": context['timestamp'].iloc[0]}],
                    freq="H"
                )

                # Generate forecasts using predictor
                forecasts = list(self.predictor.predict(dataset))
                forecast = forecasts[0]

                self.inference_time = time.time() - start_time

                if return_samples:
                    return forecast.samples

                # Handle different forecast formats
                if hasattr(forecast, 'samples'):
                    return np.median(forecast.samples, axis=0)[:horizon]
                elif hasattr(forecast, 'mean'):
                    return forecast.mean[:horizon]
                else:
                    return np.array(forecast)[:horizon]

            else:
                # Fallback: simple baseline forecast
                return self._simple_forecast(context_values, horizon)

        except Exception as e:
            print(f"Moirai prediction error: {e}")
            print("Using fallback forecast...")
            return self._simple_forecast(context_values, horizon)

    def _simple_forecast(self, values: np.ndarray, horizon: int) -> np.ndarray:
        """Simple fallback forecast using last week's same-hour values."""
        # Use seasonal naive: same hour from last week
        if len(values) >= 168:  # At least 1 week of data
            forecast = values[-168:-168+horizon]
        elif len(values) >= 24:  # At least 1 day
            # Repeat last day
            last_day = values[-24:]
            forecast = last_day[:horizon]
        else:
            forecast = np.full(horizon, np.mean(values))

        return forecast

    def predict_with_intervals(
        self,
        context: pd.DataFrame,
        horizon: int = 24,
        confidence_levels: List[float] = [0.5, 0.9]
    ) -> dict:
        """
        Generate forecasts with prediction intervals.
        """
        samples = self.predict(context, horizon, return_samples=True)

        if samples is None or len(samples.shape) == 1:
            # Fallback for simple forecast
            point_forecast = self.predict(context, horizon)
            return {
                'median': point_forecast,
                'mean': point_forecast,
                'std': np.zeros_like(point_forecast)
            }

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


class TimesFMForecaster(BaseForecaster):
    """
    Google TimesFM foundation model forecaster.

    TimesFM is a 200M parameter foundation model for time series forecasting.

    Versions:
    - TimesFM 1.0: Original release (200M params)
    - TimesFM 2.0: Improved with external covariates support

    Reference: https://github.com/google-research/timesfm
    Paper: "A decoder-only foundation model for time-series forecasting"
    """

    MODEL_VERSIONS = {
        '1.0': 'google/timesfm-1.0-200m',
        '2.0': 'google/timesfm-2.0-200m-pytorch',
        '2.5': 'google/timesfm-2.5-200m-pytorch',
    }

    def __init__(
        self,
        version: str = '1.0',
        device: str = 'auto',
        context_length: int = 512,
        horizon_length: int = 128
    ):
        """
        Initialize TimesFM forecaster.

        Args:
            version: Model version ('1.0' or '2.0')
            device: Device to run on ('auto', 'cpu', 'cuda')
            context_length: Maximum context window
            horizon_length: Maximum forecast horizon
        """
        super().__init__(
            name=f"TimesFM-{version}",
            model_type="foundation"
        )

        self.version = version
        self.model_id = self.MODEL_VERSIONS.get(version, self.MODEL_VERSIONS['1.0'])
        self.context_length = context_length
        self.horizon_length = horizon_length

        # Determine device
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = 'cuda'
            elif torch.backends.mps.is_available():
                self.device = 'cpu'  # TimesFM may not support MPS
            else:
                self.device = 'cpu'
        else:
            self.device = device

        self.model = None

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'TimesFMForecaster':
        """Load TimesFM model."""
        start_time = time.time()

        try:
            import timesfm

            print(f"Loading TimesFM {self.version} model...")
            print(f"Model: {self.model_id}")
            print(f"Device: {self.device}")

            backend = 'cpu' if self.device == 'cpu' else 'gpu'

            # Try different API versions (they changed significantly)
            loaded = False

            # Method 1: Try PyTorch version (timesfm-2.5-200m-pytorch)
            if not loaded and 'pytorch' not in self.model_id:
                try:
                    pytorch_model_id = self.model_id.replace('-200m', '-200m-pytorch')
                    print(f"Trying PyTorch model: {pytorch_model_id}")
                    self.model = timesfm.TimesFm(
                        hparams=timesfm.TimesFmHparams(
                            per_core_batch_size=32,
                            horizon_len=self.horizon_length,
                            context_len=self.context_length,
                            backend=backend,
                        ),
                        checkpoint=timesfm.TimesFmCheckpoint(
                            huggingface_repo_id=pytorch_model_id
                        ),
                    )
                    loaded = True
                    print(f"Loaded using TimesFM PyTorch model")
                except Exception as e:
                    print(f"TimesFM PyTorch model failed: {e}")

            # Method 2: TimesFM 2.5/2.0 API with hparams and checkpoint classes
            if not loaded:
                try:
                    self.model = timesfm.TimesFm(
                        hparams=timesfm.TimesFmHparams(
                            per_core_batch_size=32,
                            horizon_len=self.horizon_length,
                            context_len=self.context_length,
                            backend=backend,
                        ),
                        checkpoint=timesfm.TimesFmCheckpoint(
                            huggingface_repo_id=self.model_id
                        ),
                    )
                    loaded = True
                    print("Loaded using TimesFM 2.x API")
                except (AttributeError, TypeError) as e:
                    print(f"TimesFM 2.x API failed: {e}")

            # Method 3: TimesFM 1.0 API with load_from_checkpoint
            if not loaded:
                try:
                    self.model = timesfm.TimesFm(
                        context_len=self.context_length,
                        horizon_len=self.horizon_length,
                        input_patch_len=32,
                        output_patch_len=128,
                        num_layers=20,
                        model_dims=1280,
                        backend=backend,
                    )
                    self.model.load_from_checkpoint(repo_id=self.model_id)
                    loaded = True
                    print("Loaded using TimesFM 1.0 API")
                except (AttributeError, TypeError) as e:
                    print(f"TimesFM 1.0 API failed: {e}")

            if loaded:
                self.is_fitted = True
                self.training_time = time.time() - start_time
                print(f"TimesFM loaded in {self.training_time:.2f}s")
            else:
                raise RuntimeError("All TimesFM loading methods failed")

        except ImportError:
            print("Warning: timesfm not installed.")
            print("Install with: pip install timesfm")
            self._setup_fallback(train_data)
        except Exception as e:
            print(f"Error loading TimesFM: {e}")
            self._setup_fallback(train_data)

        return self

    def _setup_fallback(self, train_data: pd.DataFrame):
        """Setup fallback when TimesFM is not available."""
        self.is_fitted = True
        self.training_time = 0
        self._fallback_mean = train_data['load'].mean()
        self._fallback_data = train_data['load'].values
        print("TimesFM fallback mode enabled")

    def predict(
        self,
        context: pd.DataFrame,
        horizon: int = 24
    ) -> np.ndarray:
        """Generate forecasts using TimesFM."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        start_time = time.time()

        context_values = context['load'].values.astype(np.float32)

        try:
            if self.model is not None:
                # Use actual TimesFM model
                forecast, _ = self.model.forecast(
                    [context_values],
                    freq=[0]  # 0 for high frequency (hourly)
                )
                self.inference_time = time.time() - start_time
                return forecast[0][:horizon]
            else:
                # Fallback
                return self._simple_forecast(context_values, horizon)

        except Exception as e:
            print(f"TimesFM prediction error: {e}")
            return self._simple_forecast(context_values, horizon)

    def _simple_forecast(self, values: np.ndarray, horizon: int) -> np.ndarray:
        """Simple seasonal naive forecast."""
        if len(values) >= 168:
            return values[-168:-168+horizon]
        elif len(values) >= 24:
            last_day = values[-24:]
            return last_day[:horizon]
        else:
            return np.full(horizon, np.mean(values))


def main():
    """Test the Moirai forecaster."""
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', periods=168, freq='H')
    load = 10000 + 2000 * np.sin(2 * np.pi * np.arange(168) / 24) + np.random.randn(168) * 500

    context = pd.DataFrame({
        'timestamp': dates,
        'load': load
    })

    # Test Moirai
    print("Testing Moirai...")
    forecaster = MoiraiForecaster(model_size='small')
    forecaster.fit(context)
    predictions = forecaster.predict(context, horizon=24)
    print(f"Moirai predictions: {predictions[:5]}")

    # Test TimesFM
    print("\nTesting TimesFM...")
    timesfm_forecaster = TimesFMForecaster()
    timesfm_forecaster.fit(context)
    predictions = timesfm_forecaster.predict(context, horizon=24)
    print(f"TimesFM predictions: {predictions[:5]}")


if __name__ == "__main__":
    main()
