"""
Time-LLM Forecaster

Time-LLM reprograms large language models for time series forecasting.
Instead of fine-tuning, it learns to convert time series patches into
"text prototypes" that frozen LLMs can understand.

Key Innovation:
- Patch Reprogramming: Converts time series patches into text-like embeddings
- Prompt-as-Prefix: Adds domain context as learnable prompts
- Frozen LLM backbone: No LLM fine-tuning needed, only lightweight adapters

Paper: "Time-LLM: Time Series Forecasting by Reprogramming Large Language Models"
Reference: https://github.com/KimMeen/Time-LLM
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Optional, List, Dict, Tuple
import time
import warnings
import math
warnings.filterwarnings('ignore')

from .base_forecaster import BaseForecaster


class PatchEmbedding(nn.Module):
    """Convert time series into patches and embed them."""

    def __init__(
        self,
        d_model: int = 768,
        patch_len: int = 16,
        stride: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride

        # Linear projection of patches
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = nn.Embedding(512, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """
        Args:
            x: (batch_size, seq_len) time series
        Returns:
            patches: (batch_size, num_patches, d_model)
            n_patches: number of patches
        """
        batch_size, seq_len = x.shape

        # Create patches
        # Pad if necessary
        pad_len = (self.patch_len - seq_len % self.patch_len) % self.patch_len
        if pad_len > 0:
            x = torch.nn.functional.pad(x, (0, pad_len), mode='replicate')

        # Unfold into patches
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        n_patches = patches.shape[1]

        # Embed patches
        patches = self.value_embedding(patches)

        # Add positional embedding
        positions = torch.arange(n_patches, device=x.device).unsqueeze(0)
        patches = patches + self.position_embedding(positions)

        return self.dropout(patches), n_patches


class ReprogrammingLayer(nn.Module):
    """
    Reprogram time series patches into text prototype space.

    This is the key innovation of Time-LLM: learning to map time series
    patterns into the "language" that LLMs understand.
    """

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 8,
        d_keys: int = None,
        d_llm: int = 4096,
        n_text_prototypes: int = 1000
    ):
        super().__init__()

        d_keys = d_keys or (d_model // n_heads)

        self.n_heads = n_heads
        self.d_keys = d_keys

        # Query projection for time series patches
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)

        # Text prototypes (learned "vocabulary" for time series)
        self.text_prototypes = nn.Parameter(
            torch.randn(n_text_prototypes, d_llm)
        )

        # Key and value projections for text prototypes
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)

        # Output projection to LLM dimension
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reprogram time series patches to text prototype space.

        Args:
            x: (batch_size, n_patches, d_model) embedded patches
        Returns:
            reprogrammed: (batch_size, n_patches, d_llm) in LLM space
        """
        batch_size, n_patches, _ = x.shape

        # Project queries from time series
        queries = self.query_projection(x)
        queries = queries.view(batch_size, n_patches, self.n_heads, self.d_keys)

        # Project keys and values from text prototypes
        keys = self.key_projection(self.text_prototypes)
        values = self.value_projection(self.text_prototypes)

        keys = keys.view(1, -1, self.n_heads, self.d_keys).expand(batch_size, -1, -1, -1)
        values = values.view(1, -1, self.n_heads, self.d_keys).expand(batch_size, -1, -1, -1)

        # Cross-attention: time series queries attend to text prototypes
        # (batch, n_patches, heads, d_keys) x (batch, n_proto, heads, d_keys)
        scale = 1.0 / math.sqrt(self.d_keys)

        queries = queries.transpose(1, 2)  # (batch, heads, n_patches, d_keys)
        keys = keys.transpose(1, 2)        # (batch, heads, n_proto, d_keys)
        values = values.transpose(1, 2)    # (batch, heads, n_proto, d_keys)

        attn = torch.matmul(queries, keys.transpose(-2, -1)) * scale
        attn = torch.softmax(attn, dim=-1)

        reprogrammed = torch.matmul(attn, values)  # (batch, heads, n_patches, d_keys)
        reprogrammed = reprogrammed.transpose(1, 2).contiguous()  # (batch, n_patches, heads, d_keys)
        reprogrammed = reprogrammed.view(batch_size, n_patches, -1)

        return self.out_projection(reprogrammed)


class TimeLLMModel(nn.Module):
    """
    Time-LLM: Reprogramming LLMs for Time Series Forecasting.

    Architecture:
    1. Patch Embedding: Convert time series to patches
    2. Reprogramming Layer: Map patches to text prototype space
    3. Frozen LLM: Process reprogrammed embeddings
    4. Output Projection: Project to forecast
    """

    def __init__(
        self,
        seq_len: int = 512,
        pred_len: int = 24,
        d_model: int = 768,
        patch_len: int = 16,
        stride: int = 8,
        llm_model: str = 'gpt2',
        llm_dim: int = 768,
        n_text_prototypes: int = 1000,
        dropout: float = 0.1
    ):
        super().__init__()

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride
        self.llm_model_name = llm_model

        # 1. Patch Embedding
        self.patch_embedding = PatchEmbedding(
            d_model=d_model,
            patch_len=patch_len,
            stride=stride,
            dropout=dropout
        )

        # 2. Reprogramming Layer
        self.reprogramming = ReprogrammingLayer(
            d_model=d_model,
            d_llm=llm_dim,
            n_text_prototypes=n_text_prototypes
        )

        # 3. LLM backbone (frozen)
        self.llm = None
        self.llm_dim = llm_dim

        # 4. Output projection
        self.output_projection = nn.Linear(llm_dim, pred_len)

        # Normalization
        self.normalize = nn.LayerNorm(d_model)

    def load_llm(self, device: torch.device):
        """Load the frozen LLM backbone."""
        try:
            from transformers import AutoModel, AutoConfig

            print(f"Loading LLM backbone: {self.llm_model_name}")

            if 'gpt2' in self.llm_model_name.lower():
                from transformers import GPT2Model
                self.llm = GPT2Model.from_pretrained('gpt2')
                self.llm_dim = 768
            elif 'llama' in self.llm_model_name.lower():
                self.llm = AutoModel.from_pretrained(
                    'meta-llama/Llama-2-7b-hf',
                    torch_dtype=torch.float16,
                    device_map='auto'
                )
                self.llm_dim = 4096
            elif 'bert' in self.llm_model_name.lower():
                from transformers import BertModel
                self.llm = BertModel.from_pretrained('bert-base-uncased')
                self.llm_dim = 768
            else:
                # Default to GPT-2
                from transformers import GPT2Model
                self.llm = GPT2Model.from_pretrained('gpt2')
                self.llm_dim = 768

            # Freeze LLM parameters
            for param in self.llm.parameters():
                param.requires_grad = False

            self.llm.to(device)
            self.llm.eval()

            # Update output projection for correct LLM dim
            self.output_projection = nn.Linear(self.llm_dim, self.pred_len).to(device)

            print(f"LLM loaded with dim={self.llm_dim}")

        except Exception as e:
            print(f"Error loading LLM: {e}")
            print("Using lightweight fallback (no LLM)")
            self.llm = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (batch_size, seq_len) input time series
        Returns:
            forecast: (batch_size, pred_len) predictions
        """
        batch_size = x.shape[0]

        # Normalize input
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True) + 1e-5
        x_norm = (x - mean) / std

        # 1. Patch embedding
        patches, n_patches = self.patch_embedding(x_norm)

        # 2. Reprogram to text prototype space
        reprogrammed = self.reprogramming(patches)

        # 3. Pass through LLM (if available)
        if self.llm is not None:
            with torch.no_grad():
                llm_output = self.llm(inputs_embeds=reprogrammed)
                hidden_states = llm_output.last_hidden_state
        else:
            # Fallback: just use reprogrammed embeddings
            hidden_states = reprogrammed

        # 4. Output projection (use mean pooling over patches)
        pooled = hidden_states.mean(dim=1)  # (batch, llm_dim)
        forecast = self.output_projection(pooled)  # (batch, pred_len)

        # Denormalize
        forecast = forecast * std + mean

        return forecast


class TimeLLMForecaster(BaseForecaster):
    """
    Time-LLM Forecaster.

    Reprograms frozen LLMs (GPT-2, LLaMA, BERT) for time series forecasting
    using learned text prototypes.
    """

    SUPPORTED_LLMS = ['gpt2', 'llama', 'bert']

    def __init__(
        self,
        llm_backbone: str = 'gpt2',
        context_length: int = 512,
        prediction_length: int = 24,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 256,
        n_text_prototypes: int = 1000,
        device: str = 'auto',
        learning_rate: float = 1e-4,
        train_epochs: int = 10
    ):
        """
        Initialize Time-LLM forecaster.

        Args:
            llm_backbone: LLM to use ('gpt2', 'llama', 'bert')
            context_length: Input sequence length
            prediction_length: Forecast horizon
            patch_len: Length of each patch
            stride: Stride between patches
            d_model: Model dimension for patch embedding
            n_text_prototypes: Number of learned text prototypes
            device: Device to run on
            learning_rate: Learning rate for training
            train_epochs: Number of training epochs
        """
        super().__init__(
            name=f"Time-LLM-{llm_backbone}",
            model_type="foundation"
        )

        self.llm_backbone = llm_backbone
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.n_text_prototypes = n_text_prototypes
        self.learning_rate = learning_rate
        self.train_epochs = train_epochs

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

        # LLM dimension based on backbone
        llm_dims = {'gpt2': 768, 'bert': 768, 'llama': 4096}
        self.llm_dim = llm_dims.get(llm_backbone, 768)

        self.model = None

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'TimeLLMForecaster':
        """
        Build and optionally train the Time-LLM model.

        Args:
            train_data: Training data with 'load' column

        Returns:
            self
        """
        start_time = time.time()

        print(f"Initializing Time-LLM with {self.llm_backbone} backbone...")
        print(f"Device: {self.device}")

        try:
            # Initialize model
            self.model = TimeLLMModel(
                seq_len=self.context_length,
                pred_len=self.prediction_length,
                d_model=self.d_model,
                patch_len=self.patch_len,
                stride=self.stride,
                llm_model=self.llm_backbone,
                llm_dim=self.llm_dim,
                n_text_prototypes=self.n_text_prototypes
            )

            # Load LLM backbone
            self.model.load_llm(self.device)
            self.model.to(self.device)

            # Train the reprogramming layers (LLM stays frozen)
            if self.train_epochs > 0 and len(train_data) > self.context_length + self.prediction_length:
                self._train_reprogramming(train_data)

            self.is_fitted = True
            self.training_time = time.time() - start_time
            print(f"Time-LLM ready in {self.training_time:.2f}s")

        except Exception as e:
            print(f"Error initializing Time-LLM: {e}")
            print("Setting up fallback...")
            self._setup_fallback(train_data)

        return self

    def _train_reprogramming(self, train_data: pd.DataFrame):
        """Train the reprogramming layers on the training data."""
        print(f"Training reprogramming layers for {self.train_epochs} epochs...")

        values = train_data['load'].values.astype(np.float32)

        # Only train non-frozen parameters
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable_params, lr=self.learning_rate)
        criterion = nn.MSELoss()

        self.model.train()

        for epoch in range(self.train_epochs):
            total_loss = 0
            n_batches = 0

            # Create training samples
            for i in range(self.context_length, len(values) - self.prediction_length, self.prediction_length):
                context = values[i - self.context_length:i]
                target = values[i:i + self.prediction_length]

                # To tensors
                context_tensor = torch.tensor(context, dtype=torch.float32).unsqueeze(0).to(self.device)
                target_tensor = torch.tensor(target, dtype=torch.float32).unsqueeze(0).to(self.device)

                # Forward pass
                predictions = self.model(context_tensor)
                loss = criterion(predictions, target_tensor)

                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            if n_batches > 0:
                avg_loss = total_loss / n_batches
                if (epoch + 1) % 2 == 0:
                    print(f"  Epoch {epoch + 1}/{self.train_epochs}, Loss: {avg_loss:.4f}")

        self.model.eval()
        print("Training complete!")

    def _setup_fallback(self, train_data: pd.DataFrame):
        """Setup fallback when Time-LLM cannot be initialized."""
        self.is_fitted = True
        self.training_time = 0

        values = train_data['load'].values
        self._fallback_mean = np.mean(values)
        self._fallback_std = np.std(values)
        self._hourly_pattern = np.array([np.mean(values[i::24]) for i in range(24)])

        print("Time-LLM fallback mode enabled")

    def predict(
        self,
        context: pd.DataFrame,
        horizon: int = 24
    ) -> np.ndarray:
        """
        Generate forecasts using Time-LLM.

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
                self.model.eval()

                # Prepare input
                input_len = min(len(context_values), self.context_length)
                input_data = context_values[-input_len:]

                # Pad if needed
                if len(input_data) < self.context_length:
                    pad_len = self.context_length - len(input_data)
                    input_data = np.pad(input_data, (pad_len, 0), mode='edge')

                input_tensor = torch.tensor(input_data, dtype=torch.float32).unsqueeze(0).to(self.device)

                # Generate forecast
                with torch.no_grad():
                    predictions = self.model(input_tensor)

                predictions = predictions.cpu().numpy().flatten()

                self.inference_time = time.time() - start_time

                # Handle different horizon lengths
                if len(predictions) >= horizon:
                    return predictions[:horizon]
                else:
                    return np.pad(predictions, (0, horizon - len(predictions)), mode='edge')
            else:
                return self._fallback_predict(context_values, horizon)

        except Exception as e:
            print(f"Time-LLM prediction error: {e}")
            return self._fallback_predict(context_values, horizon)

    def _fallback_predict(self, values: np.ndarray, horizon: int) -> np.ndarray:
        """Fallback prediction using seasonal patterns."""
        predictions = []

        for h in range(horizon):
            target_hour = (len(values) + h) % 24

            lag_24 = values[-24 + h] if len(values) >= 24 else self._hourly_pattern[target_hour]
            lag_168 = values[-168 + h] if len(values) >= 168 else self._hourly_pattern[target_hour]
            hourly = self._hourly_pattern[target_hour]

            prediction = 0.4 * lag_24 + 0.3 * lag_168 + 0.3 * hourly
            predictions.append(prediction)

        return np.array(predictions)


class TimeLLMLightForecaster(TimeLLMForecaster):
    """
    Lightweight Time-LLM without full LLM backbone.

    Uses only the patch reprogramming idea without loading
    a full LLM, making it faster and more memory efficient.
    """

    def __init__(self, **kwargs):
        kwargs['llm_backbone'] = 'none'
        super().__init__(**kwargs)
        self.name = "Time-LLM-Light"

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'TimeLLMLightForecaster':
        """Initialize lightweight model without LLM."""
        start_time = time.time()

        print("Initializing Time-LLM-Light (no LLM backbone)...")

        try:
            self.model = TimeLLMModel(
                seq_len=self.context_length,
                pred_len=self.prediction_length,
                d_model=self.d_model,
                patch_len=self.patch_len,
                stride=self.stride,
                llm_model='none',
                llm_dim=self.d_model,  # Use d_model since no LLM
                n_text_prototypes=self.n_text_prototypes
            )

            # Don't load LLM - use reprogramming only
            self.model.llm = None
            self.model.output_projection = nn.Linear(self.d_model, self.prediction_length)
            self.model.to(self.device)

            # Train if data is available
            if self.train_epochs > 0 and len(train_data) > self.context_length + self.prediction_length:
                self._train_reprogramming(train_data)

            self.is_fitted = True
            self.training_time = time.time() - start_time
            print(f"Time-LLM-Light ready in {self.training_time:.2f}s")

        except Exception as e:
            print(f"Error: {e}")
            self._setup_fallback(train_data)

        return self


def main():
    """Test Time-LLM forecaster."""
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', periods=720, freq='H')  # 30 days
    load = 10000 + 2000 * np.sin(2 * np.pi * np.arange(720) / 24) + np.random.randn(720) * 500

    data = pd.DataFrame({
        'timestamp': dates,
        'load': load
    })

    train_data = data.iloc[:600]
    context = data.iloc[576:600]  # Last 24 hours as context

    # Test Time-LLM Light (faster)
    print("Testing Time-LLM-Light...")
    forecaster = TimeLLMLightForecaster(
        context_length=168,
        prediction_length=24,
        train_epochs=3
    )
    forecaster.fit(train_data)

    predictions = forecaster.predict(context, horizon=24)
    print(f"Predictions: {predictions[:5]}")

    # Test full Time-LLM with GPT-2
    print("\nTesting Time-LLM with GPT-2...")
    forecaster_gpt2 = TimeLLMForecaster(
        llm_backbone='gpt2',
        context_length=168,
        prediction_length=24,
        train_epochs=2
    )
    forecaster_gpt2.fit(train_data)

    predictions = forecaster_gpt2.predict(context, horizon=24)
    print(f"Predictions: {predictions[:5]}")


if __name__ == "__main__":
    main()
