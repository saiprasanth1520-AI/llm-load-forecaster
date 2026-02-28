"""
LLMTime Forecaster

Implements zero-shot time series forecasting using Large Language Models
by encoding time series as text strings.

Based on: "Large Language Models Are Zero-Shot Time Series Forecasters"
(Gruver et al., NeurIPS 2023)

Key approach:
1. Encode time series values as comma-separated text
2. Use LLM to predict continuation
3. Parse numerical predictions from LLM output
"""

import numpy as np
import pandas as pd
import os
import re
import time
from typing import Optional, List, Tuple
import warnings
warnings.filterwarnings('ignore')

from .base_forecaster import BaseForecaster


class LLMTimeForecaster(BaseForecaster):
    """
    LLMTime forecaster using OpenAI GPT models.

    This approach treats time series forecasting as a text completion task,
    leveraging the pattern recognition capabilities of LLMs.
    """

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.7,
        max_context_values: int = 200,
        num_samples: int = 10,
        decimal_places: int = 1,
        use_natural_language: bool = True,
        include_statistics: bool = True
    ):
        """
        Initialize LLMTime forecaster.

        Args:
            model: OpenAI model to use ('gpt-3.5-turbo', 'gpt-4', 'gpt-4-turbo')
            temperature: Sampling temperature (higher = more varied predictions)
            max_context_values: Maximum number of historical values to include
            num_samples: Number of prediction samples to generate
            decimal_places: Decimal precision for encoding
            use_natural_language: Whether to describe trends in natural language
            include_statistics: Whether to include statistical context
        """
        super().__init__(
            name=f"LLMTime-{model}",
            model_type="llm"
        )

        self.model = model
        self.temperature = temperature
        self.max_context_values = max_context_values
        self.num_samples = num_samples
        self.decimal_places = decimal_places
        self.use_natural_language = use_natural_language
        self.include_statistics = include_statistics

        self.client = None
        self.context_stats = {}

    def _get_api_key(self) -> str:
        """Get OpenAI API key from environment."""
        api_key = os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable not set. "
                "Set it with: export OPENAI_API_KEY='your-key'"
            )
        return api_key

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'LLMTimeForecaster':
        """
        Initialize the OpenAI client and compute context statistics.

        Args:
            train_data: Training data for computing statistics

        Returns:
            self
        """
        start_time = time.time()

        try:
            from openai import OpenAI

            api_key = self._get_api_key()
            self.client = OpenAI(api_key=api_key)

            # Compute statistics for context
            load_values = train_data['load'].values
            self.context_stats = {
                'mean': np.mean(load_values),
                'std': np.std(load_values),
                'min': np.min(load_values),
                'max': np.max(load_values),
                'median': np.median(load_values),
                'trend': self._compute_trend(load_values)
            }

            self.is_fitted = True
            self.training_time = time.time() - start_time
            print(f"LLMTime initialized with model: {self.model}")

        except ImportError:
            raise ImportError(
                "openai package not installed. "
                "Install with: pip install openai"
            )

        return self

    def _compute_trend(self, values: np.ndarray) -> str:
        """Compute trend description from values."""
        if len(values) < 24:
            return "insufficient data"

        # Compare recent vs earlier values
        recent_mean = np.mean(values[-24:])
        earlier_mean = np.mean(values[:-24])

        diff_pct = (recent_mean - earlier_mean) / earlier_mean * 100

        if diff_pct > 5:
            return "increasing"
        elif diff_pct < -5:
            return "decreasing"
        else:
            return "stable"

    def _encode_time_series(self, values: np.ndarray) -> str:
        """Encode time series as text string."""
        # Truncate to max context
        values = values[-self.max_context_values:]

        # Round to specified decimal places
        values = np.round(values, self.decimal_places)

        # Convert to string
        return ", ".join(map(str, values))

    def _create_natural_language_description(
        self,
        values: np.ndarray,
        utility_name: str = "utility"
    ) -> str:
        """Create natural language description of the time series."""
        recent = values[-24:]

        description = f"""This is hourly electricity load data for a {utility_name}.

Key statistics:
- Recent 24-hour average: {np.mean(recent):.1f} MW
- Recent 24-hour min: {np.min(recent):.1f} MW
- Recent 24-hour max: {np.max(recent):.1f} MW
- Overall trend: {self.context_stats.get('trend', 'unknown')}

The load typically shows:
- Daily pattern with peaks in morning (7-9 AM) and evening (6-9 PM)
- Lower loads during early morning hours (1-5 AM)
- Weekend loads tend to be lower than weekdays"""

        return description

    def _build_prompt(
        self,
        context_values: np.ndarray,
        horizon: int,
        utility_name: str = "utility"
    ) -> str:
        """Build the prompt for the LLM."""
        encoded_series = self._encode_time_series(context_values)

        prompt = f"""You are an expert time series forecaster. Your task is to predict the next {horizon} hourly values for electricity load data.

"""

        if self.use_natural_language:
            prompt += self._create_natural_language_description(context_values, utility_name)
            prompt += "\n\n"

        if self.include_statistics:
            prompt += f"""Historical statistics:
- Mean: {self.context_stats['mean']:.1f}
- Std: {self.context_stats['std']:.1f}
- Min: {self.context_stats['min']:.1f}
- Max: {self.context_stats['max']:.1f}

"""

        prompt += f"""Here are the most recent hourly load values (in MW):
{encoded_series}

Predict the next {horizon} hourly values. Consider the daily patterns (morning and evening peaks), the overall trend, and typical load behavior.

IMPORTANT: Respond ONLY with {horizon} comma-separated numbers representing the predicted load values for the next {horizon} hours. Do not include any explanation or text.

Predictions:"""

        return prompt

    def _parse_predictions(self, response: str, horizon: int) -> np.ndarray:
        """Parse numerical predictions from LLM response."""
        # Extract numbers from response
        numbers = re.findall(r'[\d]+\.?[\d]*', response)

        predictions = []
        for num in numbers[:horizon]:
            try:
                predictions.append(float(num))
            except ValueError:
                continue

        # Pad with mean if not enough predictions
        while len(predictions) < horizon:
            predictions.append(self.context_stats['mean'])

        return np.array(predictions[:horizon])

    def predict(
        self,
        context: pd.DataFrame,
        horizon: int = 24,
        utility_name: str = "utility"
    ) -> np.ndarray:
        """
        Generate forecasts using LLMTime approach.

        Args:
            context: Historical data with 'load' column
            horizon: Number of hours to forecast
            utility_name: Name of utility for context

        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        start_time = time.time()

        context_values = context['load'].values

        # Build prompt
        prompt = self._build_prompt(context_values, horizon, utility_name)

        # Generate multiple samples and average
        all_predictions = []

        for i in range(self.num_samples):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an expert time series forecaster. Respond only with numerical predictions."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=self.temperature,
                    max_tokens=500
                )

                response_text = response.choices[0].message.content
                predictions = self._parse_predictions(response_text, horizon)
                all_predictions.append(predictions)

            except Exception as e:
                print(f"Error in sample {i+1}: {e}")
                continue

        self.inference_time = time.time() - start_time

        if not all_predictions:
            # Fallback to simple baseline
            print("Warning: No valid predictions. Using baseline.")
            return np.full(horizon, self.context_stats['mean'])

        # Return median of samples
        return np.median(np.array(all_predictions), axis=0)

    def predict_with_samples(
        self,
        context: pd.DataFrame,
        horizon: int = 24,
        utility_name: str = "utility"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate forecasts with all samples.

        Returns:
            Tuple of (median_predictions, all_samples)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        context_values = context['load'].values
        prompt = self._build_prompt(context_values, horizon, utility_name)

        all_predictions = []

        for i in range(self.num_samples):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an expert time series forecaster. Respond only with numerical predictions."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=self.temperature,
                    max_tokens=500
                )

                response_text = response.choices[0].message.content
                predictions = self._parse_predictions(response_text, horizon)
                all_predictions.append(predictions)

            except Exception as e:
                print(f"Error in sample {i+1}: {e}")
                continue

        if not all_predictions:
            baseline = np.full(horizon, self.context_stats['mean'])
            return baseline, np.array([baseline])

        samples = np.array(all_predictions)
        return np.median(samples, axis=0), samples


class LLMTimeForecasterWithRAG(LLMTimeForecaster):
    """
    Enhanced LLMTime with Retrieval-Augmented Generation.

    Retrieves similar historical patterns to provide better context.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = f"LLMTime-RAG-{self.model}"
        self.historical_patterns = None

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'LLMTimeForecasterWithRAG':
        """Fit and store historical patterns for retrieval."""
        super().fit(train_data, **kwargs)

        # Store weekly patterns for retrieval
        values = train_data['load'].values
        self.historical_patterns = []

        # Extract daily patterns
        for i in range(0, len(values) - 24, 24):
            pattern = values[i:i+24]
            if len(pattern) == 24:
                self.historical_patterns.append(pattern)

        print(f"Stored {len(self.historical_patterns)} daily patterns for RAG")
        return self

    def _find_similar_patterns(self, recent_24h: np.ndarray, top_k: int = 3) -> List[np.ndarray]:
        """Find similar historical patterns using correlation."""
        if not self.historical_patterns:
            return []

        correlations = []
        for pattern in self.historical_patterns:
            corr = np.corrcoef(recent_24h, pattern)[0, 1]
            if not np.isnan(corr):
                correlations.append(corr)
            else:
                correlations.append(0)

        top_indices = np.argsort(correlations)[-top_k:]
        return [self.historical_patterns[i] for i in top_indices]

    def _build_prompt(
        self,
        context_values: np.ndarray,
        horizon: int,
        utility_name: str = "utility"
    ) -> str:
        """Build prompt with retrieved similar patterns."""
        base_prompt = super()._build_prompt(context_values, horizon, utility_name)

        # Find and add similar patterns
        recent_24h = context_values[-24:]
        similar_patterns = self._find_similar_patterns(recent_24h)

        if similar_patterns:
            pattern_text = "\n\nSimilar historical patterns (for reference):\n"
            for i, pattern in enumerate(similar_patterns, 1):
                pattern_str = ", ".join([f"{v:.1f}" for v in pattern])
                pattern_text += f"Pattern {i}: {pattern_str}\n"

            # Insert before the prediction request
            base_prompt = base_prompt.replace(
                "Predict the next",
                pattern_text + "\nPredict the next"
            )

        return base_prompt


def main():
    """Test the LLMTime forecaster."""
    # Check if API key is set
    if not os.environ.get('OPENAI_API_KEY'):
        print("OPENAI_API_KEY not set. Skipping test.")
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
    forecaster = LLMTimeForecaster(model='gpt-3.5-turbo', num_samples=3)
    forecaster.fit(context)

    predictions = forecaster.predict(context, horizon=24)
    print(f"Predictions shape: {predictions.shape}")
    print(f"Predictions: {predictions[:5]}")


if __name__ == "__main__":
    main()
