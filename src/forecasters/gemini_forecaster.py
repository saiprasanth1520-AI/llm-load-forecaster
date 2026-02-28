"""
Gemini Forecaster (Google)

Implements time series forecasting using Google's Gemini models.
Supports multiple prompting strategies with Gemini as the backend.

Models:
- Gemini 2.5 Pro (most capable)
- Gemini 2.5 Flash (fast, cost-effective)
"""

import numpy as np
import pandas as pd
import os
import re
import time
from typing import Optional, List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

from .base_forecaster import BaseForecaster


class GeminiForecaster(BaseForecaster):
    """
    Gemini-based forecaster using Google's Generative AI API.

    Uses Gemini's strong reasoning capabilities for time series forecasting.
    """

    MODEL_IDS = {
        'pro': 'gemini-2.5-pro',
        'flash': 'gemini-2.5-flash',
        'flash-2': 'gemini-2.0-flash',
        'pro-2': 'gemini-2.5-pro',
    }

    def __init__(
        self,
        model: str = "flash",
        temperature: float = 0.3,
        max_context_values: int = 200,
        num_samples: int = 5
    ):
        """
        Initialize Gemini forecaster.

        Args:
            model: Model variant ('pro', 'flash', 'flash-2', 'pro-2')
            temperature: Sampling temperature
            max_context_values: Maximum historical values to include
            num_samples: Number of prediction samples
        """
        super().__init__(
            name=f"Gemini-{model}",
            model_type="llm"
        )

        self.model_variant = model
        self.model_id = self.MODEL_IDS.get(model, self.MODEL_IDS['flash'])
        self.temperature = temperature
        self.max_context_values = max_context_values
        self.num_samples = num_samples

        self.client = None
        self.context_stats = {}

    def _get_api_key(self) -> str:
        """Get Google API key from environment."""
        api_key = os.environ.get('GOOGLE_API_KEY') or os.environ.get('GEMINI_API_KEY')
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY (or GEMINI_API_KEY) environment variable not set. "
                "Get your key at: https://aistudio.google.com/app/apikey "
                "Set it with: export GOOGLE_API_KEY='your-key'"
            )
        return api_key

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'GeminiForecaster':
        """
        Initialize Gemini client and compute statistics.

        Args:
            train_data: Training data with 'timestamp' and 'load' columns

        Returns:
            self
        """
        start_time = time.time()

        try:
            import google.generativeai as genai

            api_key = self._get_api_key()
            genai.configure(api_key=api_key)

            # Initialize the model
            self.client = genai.GenerativeModel(self.model_id)

            # Compute statistics for context
            load_values = train_data['load'].values
            self.context_stats = {
                'mean': np.mean(load_values),
                'std': np.std(load_values),
                'min': np.min(load_values),
                'max': np.max(load_values),
                'median': np.median(load_values),
                'trend': self._compute_trend(load_values),
                'hourly_avg': [np.mean(load_values[i::24]) for i in range(24)]
            }

            self.is_fitted = True
            self.training_time = time.time() - start_time
            print(f"Gemini forecaster initialized with model: {self.model_id}")

        except ImportError:
            raise ImportError(
                "google-generativeai package not installed. "
                "Install with: pip install google-generativeai"
            )

        return self

    def _compute_trend(self, values: np.ndarray) -> str:
        """Compute trend description."""
        if len(values) < 24:
            return "insufficient data"

        recent_mean = np.mean(values[-24:])
        earlier_mean = np.mean(values[:-24])
        diff_pct = (recent_mean - earlier_mean) / earlier_mean * 100

        if diff_pct > 5:
            return "increasing"
        elif diff_pct < -5:
            return "decreasing"
        else:
            return "stable"

    def _build_prompt(
        self,
        values: np.ndarray,
        horizon: int,
        utility_name: str = "utility"
    ) -> str:
        """Build the prompt for Gemini."""
        values = values[-self.max_context_values:]
        values_str = ", ".join([f"{v:.1f}" for v in values[-100:]])

        peak_hour = np.argmax(self.context_stats['hourly_avg'])
        trough_hour = np.argmin(self.context_stats['hourly_avg'])

        prompt = f"""You are an expert electricity load forecaster. Predict the next {horizon} hourly load values.

## Historical Context

**Statistics:**
- Mean load: {self.context_stats['mean']:.1f} MW
- Std deviation: {self.context_stats['std']:.1f} MW
- Range: {self.context_stats['min']:.1f} - {self.context_stats['max']:.1f} MW
- Recent trend: {self.context_stats['trend']}

**Daily Pattern:**
- Peak hour: {peak_hour}:00 (avg: {self.context_stats['hourly_avg'][peak_hour]:.1f} MW)
- Trough hour: {trough_hour}:00 (avg: {self.context_stats['hourly_avg'][trough_hour]:.1f} MW)

**Recent Hourly Values (most recent last):**
{values_str}

## Output Format

Respond with ONLY {horizon} comma-separated numbers representing the predicted load values for the next {horizon} hours. No explanations, just the numbers.

**Predictions:**"""

        return prompt

    def _parse_response(self, response: str, horizon: int) -> np.ndarray:
        """Parse numerical predictions from Gemini's response."""
        numbers = re.findall(r'[\d]+\.?[\d]*', response)

        predictions = []
        for num in numbers[:horizon]:
            try:
                val = float(num)
                if self.context_stats['min'] * 0.5 <= val <= self.context_stats['max'] * 1.5:
                    predictions.append(val)
            except ValueError:
                continue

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
        Generate forecasts using Gemini.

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

        prompt = self._build_prompt(context_values, horizon, utility_name)

        all_predictions = []

        for i in range(self.num_samples):
            try:
                response = self.client.generate_content(
                    prompt,
                    generation_config={
                        'temperature': self.temperature,
                        'max_output_tokens': 1024,
                    }
                )

                response_text = response.text
                predictions = self._parse_response(response_text, horizon)
                all_predictions.append(predictions)

            except Exception as e:
                print(f"Error in sample {i+1}: {e}")
                continue

        self.inference_time = time.time() - start_time

        if not all_predictions:
            print("Warning: No valid predictions from Gemini. Using baseline.")
            return np.full(horizon, self.context_stats['mean'])

        return np.median(np.array(all_predictions), axis=0)


class GeminiCoTForecaster(GeminiForecaster):
    """
    Gemini with Chain-of-Thought reasoning for forecasting.
    """

    def __init__(self, model: str = "flash", **kwargs):
        super().__init__(model=model, **kwargs)
        self.name = f"Gemini-CoT-{model}"

    def _build_prompt(self, values: np.ndarray, horizon: int, utility_name: str = "utility") -> str:
        """Build CoT prompt for Gemini."""
        values = values[-self.max_context_values:]
        recent_24 = values[-24:]
        recent_str = ", ".join([f"{v:.0f}" for v in recent_24])

        last_hour = len(values) % 24

        prompt = f"""You are an expert electricity load forecaster. Let's analyze step by step.

## Data
Last 24 hourly load values: {recent_str}

## Historical Pattern
- Average load: {self.context_stats['mean']:.0f} MW
- Peak typically at hour {np.argmax(self.context_stats['hourly_avg'])}
- Trough typically at hour {np.argmin(self.context_stats['hourly_avg'])}

## Step-by-Step Analysis

1. **Current Position**: Last reading at hour {last_hour}. Next {horizon} hours: {', '.join([str((last_hour + i + 1) % 24) for i in range(min(6, horizon))])}...

2. **Recent Trend**: Last 5 values: {', '.join([f'{v:.0f}' for v in values[-5:]])}. Is it increasing, decreasing, or stable?

3. **Daily Pattern**:
   - Night (0-5): Low
   - Morning ramp (5-9): Increasing
   - Midday (9-17): Stable
   - Evening peak (17-21): Highest
   - Night decline (21-24): Decreasing

4. **Generate Predictions**: Combine trend with daily pattern.

## Output
Output ONLY {horizon} comma-separated numbers on the final line:"""

        return prompt


class GeminiNLForecaster(GeminiForecaster):
    """
    Gemini with Natural Language paraphrasing.
    """

    def __init__(self, model: str = "flash", **kwargs):
        super().__init__(model=model, **kwargs)
        self.name = f"Gemini-NL-{model}"

    def _paraphrase_series(self, values: np.ndarray) -> str:
        """Convert time series to natural language."""
        descriptions = []
        granularity = 3

        for i in range(0, len(values) - 1, granularity):
            chunk = values[i:i+granularity+1]
            if len(chunk) < 2:
                continue

            start_val, end_val = chunk[0], chunk[-1]
            diff = end_val - start_val

            if abs(diff / start_val * 100) < 2:
                descriptions.append(f"stays around {end_val:.0f}")
            elif diff > 0:
                descriptions.append(f"rises from {start_val:.0f} to {end_val:.0f}")
            else:
                descriptions.append(f"drops from {start_val:.0f} to {end_val:.0f}")

        return ", then ".join(descriptions[-15:])

    def _build_prompt(self, values: np.ndarray, horizon: int, utility_name: str = "utility") -> str:
        """Build natural language prompt."""
        recent = values[-36:]
        paraphrase = self._paraphrase_series(recent)
        recent_str = ", ".join([f"{v:.0f}" for v in values[-12:]])

        prompt = f"""Electricity Load Forecasting

**Recent Pattern in Natural Language:**
The load {paraphrase}

**Last 12 hourly values:** {recent_str}

**Typical Behavior:**
- Morning peak: 7-9 AM
- Evening peak: 6-9 PM
- Lowest: 2-5 AM
- Average: {self.context_stats['mean']:.0f} MW

Predict the next {horizon} hourly values.
Output ONLY {horizon} comma-separated numbers:"""

        return prompt


class GeminiFewShotForecaster(GeminiForecaster):
    """
    Gemini with Few-Shot examples.
    """

    def __init__(self, model: str = "flash", num_examples: int = 3, **kwargs):
        super().__init__(model=model, **kwargs)
        self.name = f"Gemini-FewShot-{model}"
        self.num_examples = num_examples
        self.examples = []

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'GeminiFewShotForecaster':
        """Fit and extract examples."""
        super().fit(train_data, **kwargs)

        values = train_data['load'].values
        self.examples = []

        for i in range(48, len(values) - 24, 168):
            context = values[i:i+24]
            target = values[i+24:i+48]
            if len(context) == 24 and len(target) == 24:
                self.examples.append({'context': context, 'target': target})
                if len(self.examples) >= self.num_examples:
                    break

        return self

    def _build_prompt(self, values: np.ndarray, horizon: int, utility_name: str = "utility") -> str:
        """Build few-shot prompt."""
        prompt = "Forecast hourly electricity load. Examples:\n\n"

        for i, ex in enumerate(self.examples[:self.num_examples], 1):
            ctx = ", ".join([f"{v:.0f}" for v in ex['context']])
            tgt = ", ".join([f"{v:.0f}" for v in ex['target'][:horizon]])
            prompt += f"Example {i}:\nInput: {ctx}\nOutput: {tgt}\n\n"

        recent = ", ".join([f"{v:.0f}" for v in values[-24:]])
        prompt += f"Now predict:\nInput: {recent}\nOutput:"

        return prompt


class GeminiExpertForecaster(GeminiForecaster):
    """
    Gemini with domain expert persona.
    """

    def __init__(self, model: str = "pro", **kwargs):
        super().__init__(model=model, **kwargs)
        self.name = f"Gemini-Expert-{model}"

    def _build_prompt(self, values: np.ndarray, horizon: int, utility_name: str = "utility") -> str:
        """Build expert persona prompt."""
        values_str = ", ".join([f"{v:.1f}" for v in values[-100:]])

        prompt = f"""You are Dr. James Wilson, a senior grid operations analyst with 25 years of experience in electricity load forecasting for major utilities. You've developed forecasting systems used by ISO operators across North America.

A utility operator needs your expert forecast for the next {horizon} hours.

## Load Data (Hourly, MW)
{values_str}

## Your Expert Analysis Framework
From your experience:
1. Diurnal patterns: Morning (7-9 AM) and evening (6-9 PM) peaks
2. Base load patterns: Nighttime industrial loads
3. Weather impacts: Temperature-driven HVAC variations
4. Day-of-week: Weekday vs weekend differences

## Your Forecast
Provide {horizon} hourly predictions.

Output ONLY {horizon} comma-separated numbers:"""

        return prompt


def main():
    """Test Gemini forecasters."""
    api_key = os.environ.get('GOOGLE_API_KEY') or os.environ.get('GEMINI_API_KEY')
    if not api_key:
        print("GOOGLE_API_KEY not set. Skipping test.")
        return

    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', periods=168, freq='H')
    load = 10000 + 2000 * np.sin(2 * np.pi * np.arange(168) / 24) + np.random.randn(168) * 500

    context = pd.DataFrame({'timestamp': dates, 'load': load})

    for ForecasterClass in [GeminiForecaster, GeminiCoTForecaster, GeminiNLForecaster]:
        print(f"\nTesting {ForecasterClass.__name__}...")
        forecaster = ForecasterClass(model='flash', num_samples=2)
        forecaster.fit(context)
        predictions = forecaster.predict(context, horizon=24)
        print(f"Predictions: {predictions[:5]}")


if __name__ == "__main__":
    main()
