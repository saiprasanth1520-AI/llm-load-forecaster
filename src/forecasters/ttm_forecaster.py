"""
Tiny Time Mixers (TTM) Forecaster - IBM Research

TTM is a lightweight foundation model for time series forecasting.
NeurIPS 2024 paper - outperforms Chronos, Moirai, Lag-LLaMA, TimesFM.

Key Features:
- Tiny: Only 1M parameters (vs 200M+ for others)
- Fast: No attention mechanism, just MLP layers
- Runs on CPU/laptop easily
- Zero-shot and few-shot capable
- Supports multivariate and exogenous variables

Models available:
- ibm-granite/granite-timeseries-ttm-r1 (512 context)
- ibm-granite/granite-timeseries-ttm-r2 (1024 context)

Reference: https://github.com/ibm-granite/granite-tsfm
Paper: https://arxiv.org/abs/2401.03955
"""

import numpy as np
import pandas as pd
import torch
from typing import Optional, List, Dict
import time
import warnings
warnings.filterwarnings('ignore')

from .base_forecaster import BaseForecaster


class TTMForecaster(BaseForecaster):
    """
    IBM Tiny Time Mixers (TTM) forecaster.

    A lightweight foundation model that outperforms larger models
    while being extremely fast and resource-efficient.
    """

    MODEL_VARIANTS = {
        'ttm-r1': 'ibm-granite/granite-timeseries-ttm-r1',      # 512 context
        'ttm-r2': 'ibm-granite/granite-timeseries-ttm-r2',      # 1024 context
        'ttm-research': 'ibm-research/ttm-research-r2',          # Research version
    }

    def __init__(
        self,
        model_variant: str = 'ttm-r1',
        context_length: int = 512,
        prediction_length: int = 24,
        device: str = 'auto'
    ):
        """
        Initialize TTM forecaster.

        Args:
            model_variant: One of 'ttm-r1', 'ttm-r2', 'ttm-research'
            context_length: Context window length (512 or 1024)
            prediction_length: Forecast horizon
            device: Device to run on ('auto', 'cpu', 'cuda')
        """
        super().__init__(
            name=f"TTM-{model_variant}",
            model_type="foundation"
        )

        self.model_variant = model_variant
        self.model_id = self.MODEL_VARIANTS.get(model_variant, self.MODEL_VARIANTS['ttm-r1'])
        self.context_length = context_length
        self.prediction_length = prediction_length

        # Determine device
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = 'cuda'
            else:
                self.device = 'cpu'  # TTM runs great on CPU!
        else:
            self.device = device

        self.model = None
        self.config = None

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'TTMForecaster':
        """
        Load the TTM model from HuggingFace.

        Args:
            train_data: Training data (for context, not fine-tuning in zero-shot mode)

        Returns:
            self
        """
        start_time = time.time()

        try:
            # Try to import TTM from granite-tsfm
            from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction

            print(f"Loading TTM model: {self.model_id}")
            print(f"Device: {self.device}")

            # Load model with its native prediction_length (96)
            # TTM models have fixed output dimensions - we'll truncate to our horizon in predict()
            self.model = TinyTimeMixerForPrediction.from_pretrained(
                self.model_id,
                # Don't override prediction_length - use model's native 96
            )
            # Store the model's native prediction length for truncation
            self._native_prediction_length = self.model.config.prediction_length
            print(f"Model native prediction_length: {self._native_prediction_length}")

            self.model.to(self.device)
            self.model.eval()

            self.is_fitted = True
            self.training_time = time.time() - start_time
            print(f"TTM loaded in {self.training_time:.2f}s")

        except ImportError:
            print("granite-tsfm not installed. Trying alternative loading...")
            self._try_alternative_load(train_data)

        except Exception as e:
            print(f"Error loading TTM: {e}")
            self._setup_fallback(train_data)

        return self

    def _try_alternative_load(self, train_data: pd.DataFrame):
        """Try loading via transformers directly."""
        try:
            from transformers import AutoModel, AutoConfig

            print("Loading TTM via transformers...")

            self.config = AutoConfig.from_pretrained(self.model_id, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(
                self.model_id,
                config=self.config,
                trust_remote_code=True
            )
            self.model.to(self.device)
            self.model.eval()

            self.is_fitted = True
            self.training_time = 0
            print("TTM loaded via transformers")

        except Exception as e:
            print(f"Alternative loading failed: {e}")
            self._setup_fallback(train_data)

    def _setup_fallback(self, train_data: pd.DataFrame):
        """Setup fallback when TTM is not available."""
        self.is_fitted = True
        self.training_time = 0

        values = train_data['load'].values
        self._fallback_mean = np.mean(values)
        self._fallback_std = np.std(values)
        self._hourly_pattern = np.array([np.mean(values[i::24]) for i in range(24)])

        print("TTM fallback mode enabled (using pattern-based heuristics)")

    def predict(
        self,
        context: pd.DataFrame,
        horizon: int = 24
    ) -> np.ndarray:
        """
        Generate forecasts using TTM.

        Args:
            context: Historical data with 'load' column
            horizon: Number of steps to forecast

        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        start_time = time.time()

        context_values = context['load'].values.astype(np.float32)

        try:
            if self.model is not None:
                # Prepare input tensor
                # TTM expects shape: (batch_size, context_length, num_channels)
                input_len = min(len(context_values), self.context_length)
                input_data = context_values[-input_len:].reshape(1, -1, 1)
                input_tensor = torch.tensor(input_data, dtype=torch.float32).to(self.device)

                # Generate forecast
                with torch.no_grad():
                    output = self.model(input_tensor)

                    # Handle different output formats
                    if hasattr(output, 'prediction_outputs'):
                        predictions = output.prediction_outputs.cpu().numpy()
                    elif hasattr(output, 'last_hidden_state'):
                        predictions = output.last_hidden_state.cpu().numpy()
                    elif isinstance(output, torch.Tensor):
                        predictions = output.cpu().numpy()
                    else:
                        predictions = output[0].cpu().numpy()

                self.inference_time = time.time() - start_time

                # Reshape and return
                predictions = predictions.flatten()[:horizon]

                # Pad if needed
                if len(predictions) < horizon:
                    predictions = np.pad(predictions, (0, horizon - len(predictions)), mode='edge')

                return predictions

            else:
                return self._fallback_predict(context_values, horizon)

        except Exception as e:
            print(f"TTM prediction error: {e}")
            return self._fallback_predict(context_values, horizon)

    def _fallback_predict(self, values: np.ndarray, horizon: int) -> np.ndarray:
        """Fallback prediction using pattern matching."""
        predictions = []

        for h in range(horizon):
            target_hour = (len(values) + h) % 24

            # Use multiple lags
            lag_1 = values[-1] if len(values) >= 1 else self._fallback_mean
            lag_24 = values[-24 + h] if len(values) >= 24 else self._hourly_pattern[target_hour]
            lag_168 = values[-168 + h] if len(values) >= 168 else self._hourly_pattern[target_hour]

            # Weighted combination
            prediction = 0.3 * lag_1 + 0.4 * lag_24 + 0.3 * lag_168

            predictions.append(prediction)

        return np.array(predictions)


class TTMFinetunedForecaster(TTMForecaster):
    """
    TTM with few-shot fine-tuning.

    TTM can be fine-tuned with just 5% of training data
    to achieve even better performance.
    """

    def __init__(
        self,
        model_variant: str = 'ttm-r1',
        finetune_epochs: int = 5,
        learning_rate: float = 1e-4,
        **kwargs
    ):
        super().__init__(model_variant=model_variant, **kwargs)
        self.name = f"TTM-Finetuned-{model_variant}"
        self.finetune_epochs = finetune_epochs
        self.learning_rate = learning_rate

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'TTMFinetunedForecaster':
        """Load and fine-tune TTM on the training data."""
        # First load the base model
        super().fit(train_data, **kwargs)

        if self.model is not None:
            print(f"Fine-tuning TTM for {self.finetune_epochs} epochs...")

            try:
                # Simple fine-tuning loop
                optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

                values = train_data['load'].values.astype(np.float32)

                for epoch in range(self.finetune_epochs):
                    # Create training samples
                    total_loss = 0
                    n_samples = 0

                    for i in range(self.context_length, len(values) - self.prediction_length, 24):
                        context = values[i-self.context_length:i]
                        target = values[i:i+self.prediction_length]

                        input_tensor = torch.tensor(
                            context.reshape(1, -1, 1),
                            dtype=torch.float32
                        ).to(self.device)

                        target_tensor = torch.tensor(
                            target.reshape(1, -1, 1),
                            dtype=torch.float32
                        ).to(self.device)

                        # Forward pass
                        self.model.train()
                        output = self.model(input_tensor)

                        if hasattr(output, 'prediction_outputs'):
                            pred = output.prediction_outputs
                        else:
                            pred = output[0]

                        # Compute loss
                        loss = torch.nn.functional.mse_loss(pred, target_tensor)

                        # Backward pass
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()

                        total_loss += loss.item()
                        n_samples += 1

                    if n_samples > 0:
                        print(f"  Epoch {epoch+1}/{self.finetune_epochs}, Loss: {total_loss/n_samples:.4f}")

                self.model.eval()
                print("Fine-tuning complete!")

            except Exception as e:
                print(f"Fine-tuning error: {e}")
                print("Using base model without fine-tuning")

        return self


def main():
    """Test TTM forecaster."""
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', periods=336, freq='H')
    load = 10000 + 2000 * np.sin(2 * np.pi * np.arange(336) / 24) + np.random.randn(336) * 500

    context = pd.DataFrame({
        'timestamp': dates,
        'load': load
    })

    # Test TTM
    print("Testing TTM forecaster...")
    forecaster = TTMForecaster(model_variant='ttm-r1')
    forecaster.fit(context)

    predictions = forecaster.predict(context, horizon=24)
    print(f"Predictions: {predictions[:5]}")


if __name__ == "__main__":
    main()
