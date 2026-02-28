"""
Prompt-Based Forecasters

Implements various prompting strategies for LLM-based time series forecasting:

1. PromptCast - QA-style prompting
2. PatchInstruct - Patch-based prompting with reduced tokens
3. Natural Language Paraphrasing - Describe trends in text
4. Chain-of-Thought - Step-by-step reasoning
5. Few-Shot - Include examples in prompt
6. External Knowledge Enhanced - Add domain context

Reference Papers:
- "Large Language Models Are Zero-Shot Time Series Forecasters" (NeurIPS 2023)
- "Time Series Forecasting with LLMs: Understanding and Enhancing Model Capabilities"
- "Prompt-Driven Time Series Forecasting with Large Language Models"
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


class PromptCastForecaster(BaseForecaster):
    """
    PromptCast: QA-style prompting for time series forecasting.

    Formulates forecasting as a question-answering task:
    "Given the historical values X, what will the next Y values be?"
    """

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.3,
        max_context_values: int = 100,
        num_samples: int = 5
    ):
        super().__init__(
            name=f"PromptCast-{model.split('-')[0]}",
            model_type="llm"
        )

        self.model = model
        self.temperature = temperature
        self.max_context_values = max_context_values
        self.num_samples = num_samples
        self.client = None
        self.context_stats = {}

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'PromptCastForecaster':
        """Initialize OpenAI client."""
        from openai import OpenAI

        api_key = os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set")

        self.client = OpenAI(api_key=api_key)
        self.context_stats = {
            'mean': train_data['load'].mean(),
            'std': train_data['load'].std(),
            'min': train_data['load'].min(),
            'max': train_data['load'].max()
        }
        self.is_fitted = True
        return self

    def _build_prompt(self, values: np.ndarray, horizon: int) -> str:
        """Build QA-style prompt."""
        values = values[-self.max_context_values:]
        values_str = ", ".join([f"{v:.1f}" for v in values])

        prompt = f"""Question: The hourly electricity load values for the past {len(values)} hours are:
{values_str}

What will the load values be for the next {horizon} hours?

Important considerations:
- Electricity load follows daily patterns (peaks in morning 7-9 AM and evening 6-9 PM)
- Current time appears to be hour {len(values) % 24} of the day
- Values typically range from {self.context_stats['min']:.0f} to {self.context_stats['max']:.0f}

Answer with ONLY {horizon} comma-separated numbers representing the predicted hourly load values:"""

        return prompt

    def _parse_response(self, response: str, horizon: int) -> np.ndarray:
        """Parse numerical predictions from response."""
        numbers = re.findall(r'[\d]+\.?[\d]*', response)
        predictions = [float(n) for n in numbers[:horizon]]

        while len(predictions) < horizon:
            predictions.append(self.context_stats['mean'])

        return np.array(predictions[:horizon])

    def predict(self, context: pd.DataFrame, horizon: int = 24) -> np.ndarray:
        """Generate forecast using PromptCast approach."""
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        start_time = time.time()
        values = context['load'].values
        prompt = self._build_prompt(values, horizon)

        all_predictions = []
        for _ in range(self.num_samples):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=300
                )
                pred = self._parse_response(response.choices[0].message.content, horizon)
                all_predictions.append(pred)
            except Exception as e:
                print(f"Error: {e}")

        self.inference_time = time.time() - start_time

        if not all_predictions:
            return np.full(horizon, self.context_stats['mean'])

        return np.median(np.array(all_predictions), axis=0)


class PatchInstructForecaster(BaseForecaster):
    """
    PatchInstruct: Patch-based prompting to reduce token usage.

    Divides time series into patches and summarizes them,
    reducing token usage by 10-100x while maintaining accuracy.
    """

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        patch_size: int = 6,
        temperature: float = 0.3,
        num_samples: int = 5
    ):
        super().__init__(
            name=f"PatchInstruct-{model.split('-')[0]}",
            model_type="llm"
        )

        self.model = model
        self.patch_size = patch_size
        self.temperature = temperature
        self.num_samples = num_samples
        self.client = None
        self.context_stats = {}

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'PatchInstructForecaster':
        """Initialize client and compute statistics."""
        from openai import OpenAI

        api_key = os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set")

        self.client = OpenAI(api_key=api_key)

        values = train_data['load'].values
        self.context_stats = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values)
        }
        self.is_fitted = True
        return self

    def _create_patches(self, values: np.ndarray) -> List[Dict]:
        """Create patches from time series with summary statistics."""
        patches = []
        for i in range(0, len(values), self.patch_size):
            patch = values[i:i+self.patch_size]
            if len(patch) > 0:
                patches.append({
                    'start_idx': i,
                    'mean': np.mean(patch),
                    'min': np.min(patch),
                    'max': np.max(patch),
                    'trend': 'up' if patch[-1] > patch[0] else 'down' if patch[-1] < patch[0] else 'flat'
                })
        return patches

    def _build_prompt(self, values: np.ndarray, horizon: int) -> str:
        """Build patch-based prompt."""
        # Use last 48 hours of raw values
        recent_values = values[-48:]
        patches = self._create_patches(values[:-48])

        # Summarize patches
        patch_summary = "Historical pattern summary (6-hour blocks):\n"
        for i, p in enumerate(patches[-12:]):  # Last 12 patches (72 hours)
            patch_summary += f"  Block {i+1}: avg={p['mean']:.0f}, range=[{p['min']:.0f}-{p['max']:.0f}], trend={p['trend']}\n"

        recent_str = ", ".join([f"{v:.1f}" for v in recent_values])

        prompt = f"""You are forecasting hourly electricity load.

{patch_summary}

Recent 48 hourly values:
{recent_str}

Predict the next {horizon} hourly load values.

Consider:
- Daily peaks occur around hours 8-9 (morning) and 18-21 (evening)
- Minimum load typically occurs at hours 3-5 (night)
- Current pattern suggests the next hours will follow typical daily rhythm

Output ONLY {horizon} comma-separated numbers:"""

        return prompt

    def predict(self, context: pd.DataFrame, horizon: int = 24) -> np.ndarray:
        """Generate forecast using PatchInstruct."""
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        start_time = time.time()
        values = context['load'].values
        prompt = self._build_prompt(values, horizon)

        all_predictions = []
        for _ in range(self.num_samples):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are an expert at electricity load forecasting. Respond only with numbers."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=300
                )
                numbers = re.findall(r'[\d]+\.?[\d]*', response.choices[0].message.content)
                pred = [float(n) for n in numbers[:horizon]]
                while len(pred) < horizon:
                    pred.append(self.context_stats['mean'])
                all_predictions.append(pred[:horizon])
            except Exception as e:
                print(f"Error: {e}")

        self.inference_time = time.time() - start_time

        if not all_predictions:
            return np.full(horizon, self.context_stats['mean'])

        return np.median(np.array(all_predictions), axis=0)


class NaturalLanguageForecaster(BaseForecaster):
    """
    Natural Language Paraphrasing approach.

    Converts time series to natural language descriptions:
    "The load rises from 9000 to 10500, then decreases to 9800..."

    Research shows this can dramatically improve forecasting accuracy.
    """

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.3,
        granularity: int = 3,  # How many values to describe together
        num_samples: int = 5
    ):
        super().__init__(
            name=f"NL-Paraphrase-{model.split('-')[0]}",
            model_type="llm"
        )

        self.model = model
        self.temperature = temperature
        self.granularity = granularity
        self.num_samples = num_samples
        self.client = None
        self.context_stats = {}

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'NaturalLanguageForecaster':
        """Initialize client."""
        from openai import OpenAI

        api_key = os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set")

        self.client = OpenAI(api_key=api_key)
        self.context_stats = {
            'mean': train_data['load'].mean(),
            'std': train_data['load'].std(),
            'min': train_data['load'].min(),
            'max': train_data['load'].max()
        }
        self.is_fitted = True
        return self

    def _paraphrase_series(self, values: np.ndarray) -> str:
        """Convert time series to natural language description."""
        descriptions = []

        for i in range(0, len(values) - 1, self.granularity):
            chunk = values[i:i+self.granularity+1]
            if len(chunk) < 2:
                continue

            start_val = chunk[0]
            end_val = chunk[-1]
            diff = end_val - start_val
            pct_change = (diff / start_val) * 100 if start_val != 0 else 0

            if abs(pct_change) < 2:
                direction = "remains stable around"
                descriptions.append(f"{direction} {end_val:.0f}")
            elif diff > 0:
                descriptions.append(f"rises from {start_val:.0f} to {end_val:.0f}")
            else:
                descriptions.append(f"falls from {start_val:.0f} to {end_val:.0f}")

        return ", then ".join(descriptions[-20:])  # Last 20 movements

    def _build_prompt(self, values: np.ndarray, horizon: int) -> str:
        """Build natural language prompt."""
        # Recent values as text
        recent = values[-24:]
        paraphrase = self._paraphrase_series(recent)

        # Also include raw recent values
        recent_str = ", ".join([f"{v:.0f}" for v in recent[-12:]])

        prompt = f"""Electricity Load Forecasting Task

The recent load pattern: {paraphrase}

Most recent 12 hourly values: {recent_str}

The load typically:
- Peaks in the morning (7-9 AM) and evening (6-9 PM)
- Is lowest during early morning hours (2-5 AM)
- Average is around {self.context_stats['mean']:.0f} MW

Based on this pattern, predict the next {horizon} hourly load values.
Output ONLY {horizon} comma-separated numbers:"""

        return prompt

    def predict(self, context: pd.DataFrame, horizon: int = 24) -> np.ndarray:
        """Generate forecast using natural language paraphrasing."""
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        start_time = time.time()
        values = context['load'].values
        prompt = self._build_prompt(values, horizon)

        all_predictions = []
        for _ in range(self.num_samples):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are an expert electricity load forecaster. Output only numbers."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=300
                )
                numbers = re.findall(r'[\d]+\.?[\d]*', response.choices[0].message.content)
                pred = [float(n) for n in numbers[:horizon]]
                while len(pred) < horizon:
                    pred.append(self.context_stats['mean'])
                all_predictions.append(pred[:horizon])
            except Exception as e:
                print(f"Error: {e}")

        self.inference_time = time.time() - start_time

        if not all_predictions:
            return np.full(horizon, self.context_stats['mean'])

        return np.median(np.array(all_predictions), axis=0)


class ChainOfThoughtForecaster(BaseForecaster):
    """
    Chain-of-Thought (CoT) prompting for forecasting.

    Guides the LLM through step-by-step reasoning:
    1. Identify current time of day
    2. Analyze recent trend
    3. Consider seasonal patterns
    4. Generate prediction
    """

    def __init__(
        self,
        model: str = "gpt-4",  # CoT works better with larger models
        temperature: float = 0.3,
        num_samples: int = 3
    ):
        super().__init__(
            name=f"CoT-{model.split('-')[0]}",
            model_type="llm"
        )

        self.model = model
        self.temperature = temperature
        self.num_samples = num_samples
        self.client = None
        self.context_stats = {}

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'ChainOfThoughtForecaster':
        """Initialize client."""
        from openai import OpenAI

        api_key = os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set")

        self.client = OpenAI(api_key=api_key)

        values = train_data['load'].values
        self.context_stats = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'hourly_avg': [np.mean(values[i::24]) for i in range(24)]
        }
        self.is_fitted = True
        return self

    def _build_prompt(self, values: np.ndarray, horizon: int) -> str:
        """Build Chain-of-Thought prompt."""
        recent_24 = values[-24:]
        recent_str = ", ".join([f"{v:.0f}" for v in recent_24])

        # Calculate some statistics for context
        last_hour = len(values) % 24
        recent_trend = "increasing" if values[-1] > values[-6] else "decreasing" if values[-1] < values[-6] else "stable"

        prompt = f"""You are an expert at forecasting electricity load. Let's think step by step.

## Historical Data
Last 24 hourly values: {recent_str}

## Historical Averages by Hour
{', '.join([f'Hour {i}: {self.context_stats["hourly_avg"][i]:.0f}' for i in range(24)])}

## Analysis Steps

Step 1 - Current Time Analysis:
The last value corresponds to hour {last_hour} of the day. The next {horizon} hours will be hours {', '.join([str((last_hour + i + 1) % 24) for i in range(min(6, horizon))])}...

Step 2 - Recent Trend:
The recent trend is {recent_trend}. Last value: {values[-1]:.0f}, 6 hours ago: {values[-6]:.0f}

Step 3 - Expected Pattern:
Based on typical daily patterns:
- Morning peak (7-9 AM): Higher demand for work/school
- Midday dip: Moderate demand
- Evening peak (6-9 PM): Highest demand (cooking, heating/cooling)
- Night trough (1-5 AM): Lowest demand

Step 4 - Generate Predictions:
For each of the next {horizon} hours, predict the load considering:
- The expected hour of day
- The historical average for that hour
- The recent trend
- Any momentum from the last few hours

## Final Answer
Output ONLY {horizon} comma-separated numbers for the next {horizon} hours:"""

        return prompt

    def predict(self, context: pd.DataFrame, horizon: int = 24) -> np.ndarray:
        """Generate forecast using Chain-of-Thought reasoning."""
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        start_time = time.time()
        values = context['load'].values
        prompt = self._build_prompt(values, horizon)

        all_predictions = []
        for _ in range(self.num_samples):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=600
                )

                # Extract the final numbers from the response
                content = response.choices[0].message.content
                # Look for the numbers after "Final Answer" or at the end
                numbers = re.findall(r'[\d]+\.?[\d]*', content.split("Final Answer")[-1] if "Final Answer" in content else content)
                pred = [float(n) for n in numbers[:horizon]]

                while len(pred) < horizon:
                    pred.append(self.context_stats['mean'])
                all_predictions.append(pred[:horizon])

            except Exception as e:
                print(f"Error: {e}")

        self.inference_time = time.time() - start_time

        if not all_predictions:
            return np.full(horizon, self.context_stats['mean'])

        return np.median(np.array(all_predictions), axis=0)


class FewShotForecaster(BaseForecaster):
    """
    Few-Shot prompting with examples.

    Provides examples of input-output pairs to guide the model.
    """

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.3,
        num_examples: int = 3,
        num_samples: int = 5
    ):
        super().__init__(
            name=f"FewShot-{model.split('-')[0]}",
            model_type="llm"
        )

        self.model = model
        self.temperature = temperature
        self.num_examples = num_examples
        self.num_samples = num_samples
        self.client = None
        self.context_stats = {}
        self.examples = []

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'FewShotForecaster':
        """Initialize client and extract examples from training data."""
        from openai import OpenAI

        api_key = os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set")

        self.client = OpenAI(api_key=api_key)

        values = train_data['load'].values
        self.context_stats = {
            'mean': np.mean(values),
            'std': np.std(values)
        }

        # Extract examples (24h context -> 24h prediction)
        self.examples = []
        for i in range(48, len(values) - 24, 168):  # Sample every week
            context = values[i:i+24]
            target = values[i+24:i+48]
            if len(context) == 24 and len(target) == 24:
                self.examples.append({
                    'context': context,
                    'target': target
                })
                if len(self.examples) >= self.num_examples:
                    break

        self.is_fitted = True
        return self

    def _build_prompt(self, values: np.ndarray, horizon: int) -> str:
        """Build few-shot prompt with examples."""
        prompt = "You are forecasting hourly electricity load. Here are some examples:\n\n"

        for i, ex in enumerate(self.examples[:self.num_examples], 1):
            context_str = ", ".join([f"{v:.0f}" for v in ex['context']])
            target_str = ", ".join([f"{v:.0f}" for v in ex['target'][:horizon]])
            prompt += f"Example {i}:\n"
            prompt += f"Input (last 24 hours): {context_str}\n"
            prompt += f"Output (next {horizon} hours): {target_str}\n\n"

        # Actual prediction request
        recent_str = ", ".join([f"{v:.0f}" for v in values[-24:]])
        prompt += f"Now predict:\n"
        prompt += f"Input (last 24 hours): {recent_str}\n"
        prompt += f"Output (next {horizon} hours):"

        return prompt

    def predict(self, context: pd.DataFrame, horizon: int = 24) -> np.ndarray:
        """Generate forecast using few-shot learning."""
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        start_time = time.time()
        values = context['load'].values
        prompt = self._build_prompt(values, horizon)

        all_predictions = []
        for _ in range(self.num_samples):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=300
                )
                numbers = re.findall(r'[\d]+\.?[\d]*', response.choices[0].message.content)
                pred = [float(n) for n in numbers[:horizon]]
                while len(pred) < horizon:
                    pred.append(self.context_stats['mean'])
                all_predictions.append(pred[:horizon])
            except Exception as e:
                print(f"Error: {e}")

        self.inference_time = time.time() - start_time

        if not all_predictions:
            return np.full(horizon, self.context_stats['mean'])

        return np.median(np.array(all_predictions), axis=0)


class ExternalKnowledgeForecaster(BaseForecaster):
    """
    External Knowledge Enhanced forecasting.

    Adds domain-specific context about electricity load patterns
    to improve prediction accuracy.
    """

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.3,
        num_samples: int = 5
    ):
        super().__init__(
            name=f"ExtKnowledge-{model.split('-')[0]}",
            model_type="llm"
        )

        self.model = model
        self.temperature = temperature
        self.num_samples = num_samples
        self.client = None
        self.context_stats = {}

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'ExternalKnowledgeForecaster':
        """Initialize client and compute domain statistics."""
        from openai import OpenAI

        api_key = os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set")

        self.client = OpenAI(api_key=api_key)

        values = train_data['load'].values
        timestamps = train_data['timestamp']

        # Compute detailed statistics
        self.context_stats = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'hourly_avg': [np.mean(values[i::24]) for i in range(24)],
        }

        # Day of week patterns if enough data
        if len(values) >= 168:
            self.context_stats['weekday_avg'] = np.mean(values[:120])  # Mon-Fri
            self.context_stats['weekend_avg'] = np.mean(values[120:168])  # Sat-Sun

        self.is_fitted = True
        return self

    def _build_prompt(self, values: np.ndarray, horizon: int) -> str:
        """Build prompt with external knowledge."""
        recent_str = ", ".join([f"{v:.0f}" for v in values[-24:]])

        # Domain knowledge
        knowledge = """
## Domain Knowledge: Electricity Load Patterns

### Daily Patterns:
- Early morning (00:00-05:00): Low demand, base load only
- Morning ramp (05:00-09:00): Rapid increase as people wake up
- Morning peak (07:00-09:00): First peak due to morning activities
- Midday plateau (09:00-17:00): Relatively stable, commercial demand
- Evening ramp (17:00-19:00): Increase as people return home
- Evening peak (18:00-21:00): Highest demand (cooking, HVAC, entertainment)
- Night decline (21:00-00:00): Gradual decrease to base load

### Influencing Factors:
- Temperature: Hot/cold weather increases HVAC load
- Day of week: Weekdays higher than weekends
- Holidays: Lower demand similar to weekends
- Season: Summer/winter peaks due to HVAC

### Statistical Summary from Historical Data:
"""

        # Add computed statistics
        knowledge += f"- Average load: {self.context_stats['mean']:.0f} MW\n"
        knowledge += f"- Load range: {self.context_stats['min']:.0f} - {self.context_stats['max']:.0f} MW\n"

        # Hourly averages
        peak_hour = np.argmax(self.context_stats['hourly_avg'])
        trough_hour = np.argmin(self.context_stats['hourly_avg'])
        knowledge += f"- Peak hour: {peak_hour}:00 (avg: {self.context_stats['hourly_avg'][peak_hour]:.0f} MW)\n"
        knowledge += f"- Trough hour: {trough_hour}:00 (avg: {self.context_stats['hourly_avg'][trough_hour]:.0f} MW)\n"

        prompt = f"""{knowledge}

## Current Data
Last 24 hourly values: {recent_str}

## Task
Predict the next {horizon} hourly load values, considering:
1. The time of day pattern (what hours are we predicting?)
2. The recent trend in the data
3. Historical averages for each hour

Output ONLY {horizon} comma-separated numbers:"""

        return prompt

    def predict(self, context: pd.DataFrame, horizon: int = 24) -> np.ndarray:
        """Generate forecast with external knowledge."""
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        start_time = time.time()
        values = context['load'].values
        prompt = self._build_prompt(values, horizon)

        all_predictions = []
        for _ in range(self.num_samples):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are an expert electricity load forecaster with deep domain knowledge."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=300
                )
                numbers = re.findall(r'[\d]+\.?[\d]*', response.choices[0].message.content)
                pred = [float(n) for n in numbers[:horizon]]
                while len(pred) < horizon:
                    pred.append(self.context_stats['mean'])
                all_predictions.append(pred[:horizon])
            except Exception as e:
                print(f"Error: {e}")

        self.inference_time = time.time() - start_time

        if not all_predictions:
            return np.full(horizon, self.context_stats['mean'])

        return np.median(np.array(all_predictions), axis=0)


def main():
    """Test prompt forecasters."""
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

    # Test each forecaster
    forecasters = [
        PromptCastForecaster(num_samples=2),
        PatchInstructForecaster(num_samples=2),
        NaturalLanguageForecaster(num_samples=2),
        FewShotForecaster(num_samples=2),
        ExternalKnowledgeForecaster(num_samples=2)
    ]

    for forecaster in forecasters:
        print(f"\nTesting {forecaster.name}...")
        forecaster.fit(context)
        pred = forecaster.predict(context, horizon=24)
        print(f"Predictions: {pred[:5]}")


if __name__ == "__main__":
    main()
