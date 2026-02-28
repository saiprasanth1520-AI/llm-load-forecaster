"""
Claude Forecaster (Anthropic)

Implements time series forecasting using Anthropic's Claude models.
Similar to LLMTime approach but using Claude API.

Supports:
- Claude 3.5 Sonnet
- Claude 3 Opus
- Claude 3 Haiku (fast, cost-effective)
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


class ClaudeForecaster(BaseForecaster):
    """
    Claude-based forecaster using Anthropic's API.

    Uses Claude's strong reasoning capabilities for time series forecasting.
    """

    MODEL_IDS = {
        'sonnet': 'claude-sonnet-4-20250514',
        'opus': 'claude-opus-4-20250514',
        'haiku': 'claude-3-5-haiku-20241022',
        'sonnet-3.5': 'claude-3-5-sonnet-20241022',
    }

    def __init__(
        self,
        model: str = "sonnet",
        temperature: float = 0.3,
        max_context_values: int = 200,
        num_samples: int = 5,
        use_thinking: bool = False
    ):
        """
        Initialize Claude forecaster.

        Args:
            model: Model variant ('sonnet', 'opus', 'haiku', 'sonnet-3.5')
            temperature: Sampling temperature
            max_context_values: Maximum historical values to include
            num_samples: Number of prediction samples
            use_thinking: Whether to use extended thinking (for complex analysis)
        """
        super().__init__(
            name=f"Claude-{model}",
            model_type="llm"
        )

        self.model_variant = model
        self.model_id = self.MODEL_IDS.get(model, self.MODEL_IDS['sonnet'])
        self.temperature = temperature
        self.max_context_values = max_context_values
        self.num_samples = num_samples
        self.use_thinking = use_thinking

        self.client = None
        self.context_stats = {}

    def _get_api_key(self) -> str:
        """Get Anthropic API key from environment."""
        api_key = os.environ.get('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY environment variable not set. "
                "Get your key at: https://console.anthropic.com/ "
                "Set it with: export ANTHROPIC_API_KEY='your-key'"
            )
        return api_key

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'ClaudeForecaster':
        """
        Initialize Claude client and compute statistics.

        Args:
            train_data: Training data with 'timestamp' and 'load' columns

        Returns:
            self
        """
        start_time = time.time()

        try:
            import anthropic

            api_key = self._get_api_key()
            self.client = anthropic.Anthropic(api_key=api_key)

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
            print(f"Claude forecaster initialized with model: {self.model_id}")

        except ImportError:
            raise ImportError(
                "anthropic package not installed. "
                "Install with: pip install anthropic"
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
        """Build the prompt for Claude."""
        # Truncate to max context
        values = values[-self.max_context_values:]
        values_str = ", ".join([f"{v:.1f}" for v in values[-100:]])  # Last 100 for prompt

        # Find peak and trough hours
        peak_hour = np.argmax(self.context_stats['hourly_avg'])
        trough_hour = np.argmin(self.context_stats['hourly_avg'])

        prompt = f"""You are an expert electricity load forecaster. Your task is to predict the next {horizon} hourly load values.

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

## Task

Predict the next {horizon} hourly load values. The predictions should:
1. Follow the typical daily pattern (morning and evening peaks)
2. Be consistent with the recent trend
3. Stay within the historical range
4. Account for the time of day continuity

## Output Format

Respond with ONLY {horizon} comma-separated numbers representing the predicted load values for the next {horizon} hours. No explanations, just the numbers.

**Predictions:**"""

        return prompt

    def _parse_response(self, response: str, horizon: int) -> np.ndarray:
        """Parse numerical predictions from Claude's response."""
        # Extract all numbers from the response
        numbers = re.findall(r'[\d]+\.?[\d]*', response)

        predictions = []
        for num in numbers[:horizon]:
            try:
                val = float(num)
                # Sanity check: should be within reasonable range
                if self.context_stats['min'] * 0.5 <= val <= self.context_stats['max'] * 1.5:
                    predictions.append(val)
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
        Generate forecasts using Claude.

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
                message = self.client.messages.create(
                    model=self.model_id,
                    max_tokens=1024,
                    temperature=self.temperature,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ]
                )

                response_text = message.content[0].text
                predictions = self._parse_response(response_text, horizon)
                all_predictions.append(predictions)

            except Exception as e:
                print(f"Error in sample {i+1}: {e}")
                continue

        self.inference_time = time.time() - start_time

        if not all_predictions:
            print("Warning: No valid predictions from Claude. Using baseline.")
            return np.full(horizon, self.context_stats['mean'])

        return np.median(np.array(all_predictions), axis=0)

    def predict_with_analysis(
        self,
        context: pd.DataFrame,
        horizon: int = 24
    ) -> Tuple[np.ndarray, str]:
        """
        Generate forecasts with Claude's analysis explanation.

        Returns:
            Tuple of (predictions, analysis_text)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        context_values = context['load'].values
        values_str = ", ".join([f"{v:.1f}" for v in context_values[-50:]])

        analysis_prompt = f"""You are an expert electricity load forecaster. Analyze this time series and provide predictions.

**Recent 50 Hourly Load Values:**
{values_str}

**Historical Statistics:**
- Mean: {self.context_stats['mean']:.1f} MW
- Range: {self.context_stats['min']:.1f} - {self.context_stats['max']:.1f} MW

Please:
1. Briefly analyze the pattern you observe (2-3 sentences)
2. Predict the next {horizon} hourly values

Format your response as:
ANALYSIS: [your brief analysis]
PREDICTIONS: [comma-separated numbers]"""

        try:
            message = self.client.messages.create(
                model=self.model_id,
                max_tokens=2048,
                temperature=self.temperature,
                messages=[{"role": "user", "content": analysis_prompt}]
            )

            response_text = message.content[0].text

            # Extract analysis and predictions
            analysis = ""
            if "ANALYSIS:" in response_text:
                analysis = response_text.split("ANALYSIS:")[1].split("PREDICTIONS:")[0].strip()

            predictions = self._parse_response(response_text, horizon)

            return predictions, analysis

        except Exception as e:
            print(f"Error: {e}")
            return np.full(horizon, self.context_stats['mean']), "Error generating analysis"


class ClaudeCoTForecaster(ClaudeForecaster):
    """
    Claude with Chain-of-Thought reasoning for forecasting.

    Uses Claude's strong reasoning capabilities with explicit
    step-by-step thinking.
    """

    def __init__(self, model: str = "sonnet", **kwargs):
        super().__init__(model=model, **kwargs)
        self.name = f"Claude-CoT-{model}"

    def _build_prompt(self, values: np.ndarray, horizon: int, utility_name: str = "utility") -> str:
        """Build CoT prompt for Claude."""
        values = values[-self.max_context_values:]
        recent_24 = values[-24:]
        recent_str = ", ".join([f"{v:.0f}" for v in recent_24])

        last_hour = len(values) % 24

        prompt = f"""You are an expert electricity load forecaster. Let's think through this step by step.

## Data
Last 24 hourly load values: {recent_str}

## Historical Pattern
- Average load: {self.context_stats['mean']:.0f} MW
- Peak typically at hour {np.argmax(self.context_stats['hourly_avg'])}
- Trough typically at hour {np.argmin(self.context_stats['hourly_avg'])}

## Think Step by Step

1. **Current Position**: The last reading is at hour {last_hour}. What hours are we predicting?

2. **Recent Trend**: Looking at the last few values ({values[-5:]:.0f}...), is the load increasing, decreasing, or stable?

3. **Daily Pattern**: For each upcoming hour, what's the typical behavior?
   - Early morning (0-5): Low base load
   - Morning ramp (5-9): Increasing
   - Midday (9-17): Moderate, stable
   - Evening peak (17-21): Highest
   - Night decline (21-24): Decreasing

4. **Prediction**: Combine the trend with the daily pattern.

## Output
After your analysis, output ONLY {horizon} comma-separated numbers on the last line.

Think through it, then give your final predictions:"""

        return prompt


class ClaudeExpertForecaster(ClaudeForecaster):
    """
    Claude with domain expert persona for electricity load forecasting.
    """

    def __init__(self, model: str = "sonnet", **kwargs):
        super().__init__(model=model, **kwargs)
        self.name = f"Claude-Expert-{model}"

    def _build_prompt(self, values: np.ndarray, horizon: int, utility_name: str = "utility") -> str:
        """Build expert persona prompt."""
        values = values[-100:]
        values_str = ", ".join([f"{v:.1f}" for v in values])

        prompt = f"""You are Dr. Sarah Chen, a senior power systems analyst with 20 years of experience in electricity load forecasting at major utilities. You've published extensively on short-term load forecasting and have developed proprietary models used by grid operators worldwide.

A junior analyst has asked you to review this load data and provide a 24-hour forecast.

## Load Data (Hourly, MW)
{values_str}

## Your Analysis Framework
Based on your experience, you know that electricity load follows:
1. **Diurnal patterns**: Morning and evening peaks driven by human activity
2. **Weather sensitivity**: Temperature drives HVAC load
3. **Day-of-week effects**: Weekdays differ from weekends
4. **Momentum**: Recent trends often continue short-term

## Your Forecast
Provide your expert forecast for the next {horizon} hours.

Output ONLY {horizon} comma-separated numbers (no explanation needed - the junior analyst will ask follow-up questions if needed):"""

        return prompt


def main():
    """Test Claude forecaster."""
    if not os.environ.get('ANTHROPIC_API_KEY'):
        print("ANTHROPIC_API_KEY not set. Skipping test.")
        return

    # Create sample data
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', periods=168, freq='H')
    load = 10000 + 2000 * np.sin(2 * np.pi * np.arange(168) / 24) + np.random.randn(168) * 500

    context = pd.DataFrame({
        'timestamp': dates,
        'load': load
    })

    # Test forecasters
    for ForecasterClass in [ClaudeForecaster, ClaudeCoTForecaster, ClaudeExpertForecaster]:
        print(f"\nTesting {ForecasterClass.__name__}...")
        forecaster = ForecasterClass(model='haiku', num_samples=2)
        forecaster.fit(context)
        predictions = forecaster.predict(context, horizon=24)
        print(f"Predictions: {predictions[:5]}")


if __name__ == "__main__":
    main()
