"""
Unified LLM Forecaster

A single forecaster class that supports:
- Multiple LLM backends (OpenAI GPT, Anthropic Claude, Google Gemini)
- Multiple prompting strategies (LLMTime, PromptCast, CoT, Few-Shot, etc.)

This enables fair comparison of the same approach across different LLMs.
"""

import numpy as np
import pandas as pd
import re
import time
from typing import Optional, List, Dict, Any
import warnings
warnings.filterwarnings('ignore')

from .base_forecaster import BaseForecaster
from .llm_client import get_llm_client_by_name, BaseLLMClient, LLMResponse


class UnifiedLLMForecaster(BaseForecaster):
    """
    Unified LLM forecaster supporting multiple backends and prompting strategies.

    Prompting Strategies:
    - 'llmtime': Text encoding of time series (original LLMTime approach)
    - 'promptcast': QA-style prompting
    - 'cot': Chain-of-Thought reasoning
    - 'fewshot': Few-shot learning with examples
    - 'nl': Natural language paraphrasing
    - 'expert': Domain expert persona
    - 'patchinstruct': Patch-based token-efficient prompting
    - 'extknowledge': External knowledge enhanced

    LLM Backends:
    - 'gpt-3.5', 'gpt-4', 'gpt-4o' (OpenAI)
    - 'claude-sonnet', 'claude-haiku', 'claude-opus' (Anthropic)
    - 'gemini-flash', 'gemini-pro' (Google)
    """

    STRATEGIES = ['llmtime', 'promptcast', 'cot', 'fewshot', 'nl', 'expert', 'patchinstruct', 'extknowledge']

    def __init__(
        self,
        llm: str = 'gpt-3.5',
        strategy: str = 'llmtime',
        temperature: float = 0.3,
        max_context_values: int = 200,
        num_samples: int = 5
    ):
        """
        Initialize the unified forecaster.

        Args:
            llm: LLM backend ('gpt-3.5', 'gpt-4', 'claude-sonnet', 'gemini-flash', etc.)
            strategy: Prompting strategy ('llmtime', 'promptcast', 'cot', etc.)
            temperature: Sampling temperature
            max_context_values: Maximum historical values in prompt
            num_samples: Number of prediction samples to average
        """
        # Create readable name
        strategy_names = {
            'llmtime': 'LLMTime',
            'promptcast': 'PromptCast',
            'cot': 'CoT',
            'fewshot': 'FewShot',
            'nl': 'NatLang',
            'expert': 'Expert',
            'patchinstruct': 'PatchInst',
            'extknowledge': 'ExtKnow'
        }

        name = f"{strategy_names.get(strategy, strategy)}-{llm}"

        super().__init__(name=name, model_type="llm")

        self.llm_name = llm
        self.strategy = strategy
        self.temperature = temperature
        self.max_context_values = max_context_values
        self.num_samples = num_samples

        self.client: Optional[BaseLLMClient] = None
        self.context_stats = {}
        self.examples = []  # For few-shot

        # Usage tracking - critical for LLM cost analysis
        self.usage_stats = {
            'total_input_tokens': 0,
            'total_output_tokens': 0,
            'total_tokens': 0,
            'total_cost_usd': 0.0,
            'call_count': 0,
            'total_execution_time': 0.0,
            'provider': '',
            'model': ''
        }

    def fit(self, train_data: pd.DataFrame, **kwargs) -> 'UnifiedLLMForecaster':
        """
        Initialize LLM client and compute statistics.

        Args:
            train_data: Training data with 'timestamp' and 'load' columns

        Returns:
            self
        """
        start_time = time.time()

        # Initialize LLM client
        self.client = get_llm_client_by_name(self.llm_name, self.temperature)
        print(f"Initialized {self.client.provider} client with model: {self.client.model_id}")

        # Compute statistics
        load_values = train_data['load'].values
        self.context_stats = {
            'mean': np.mean(load_values),
            'std': np.std(load_values),
            'min': np.min(load_values),
            'max': np.max(load_values),
            'median': np.median(load_values),
            'hourly_avg': [np.mean(load_values[i::24]) for i in range(24)]
        }

        # Compute trend
        if len(load_values) >= 48:
            recent = np.mean(load_values[-24:])
            earlier = np.mean(load_values[-48:-24])
            diff_pct = (recent - earlier) / earlier * 100
            self.context_stats['trend'] = 'increasing' if diff_pct > 5 else 'decreasing' if diff_pct < -5 else 'stable'
        else:
            self.context_stats['trend'] = 'unknown'

        # Extract examples for few-shot
        if self.strategy == 'fewshot':
            self._extract_examples(load_values)

        self.is_fitted = True
        self.training_time = time.time() - start_time

        return self

    def _extract_examples(self, values: np.ndarray, num_examples: int = 3):
        """Extract examples for few-shot learning."""
        self.examples = []
        for i in range(48, len(values) - 24, 168):
            context = values[i:i+24]
            target = values[i+24:i+48]
            if len(context) == 24 and len(target) == 24:
                self.examples.append({'context': context, 'target': target})
                if len(self.examples) >= num_examples:
                    break

    def _build_prompt(self, values: np.ndarray, horizon: int) -> str:
        """Build prompt based on the selected strategy."""
        if self.strategy == 'llmtime':
            return self._prompt_llmtime(values, horizon)
        elif self.strategy == 'promptcast':
            return self._prompt_promptcast(values, horizon)
        elif self.strategy == 'cot':
            return self._prompt_cot(values, horizon)
        elif self.strategy == 'fewshot':
            return self._prompt_fewshot(values, horizon)
        elif self.strategy == 'nl':
            return self._prompt_natural_language(values, horizon)
        elif self.strategy == 'expert':
            return self._prompt_expert(values, horizon)
        elif self.strategy == 'patchinstruct':
            return self._prompt_patchinstruct(values, horizon)
        elif self.strategy == 'extknowledge':
            return self._prompt_extknowledge(values, horizon)
        else:
            return self._prompt_llmtime(values, horizon)

    def _prompt_llmtime(self, values: np.ndarray, horizon: int) -> str:
        """LLMTime: Simple text encoding of time series."""
        values = values[-self.max_context_values:]
        values_str = ", ".join([f"{v:.1f}" for v in values])

        return f"""You are a time series forecaster. Given historical hourly electricity load values, predict the next {horizon} values.

Historical values (hourly load in MW):
{values_str}

Statistics: mean={self.context_stats['mean']:.0f}, min={self.context_stats['min']:.0f}, max={self.context_stats['max']:.0f}

Predict the next {horizon} hourly values. Output ONLY {horizon} comma-separated numbers:"""

    def _prompt_promptcast(self, values: np.ndarray, horizon: int) -> str:
        """PromptCast: QA-style prompting."""
        values = values[-100:]
        values_str = ", ".join([f"{v:.1f}" for v in values])

        return f"""Question: The hourly electricity load values for the past {len(values)} hours are:
{values_str}

The typical daily pattern shows peaks around 7-9 AM and 6-9 PM, with lowest values at 2-5 AM.
Average load is {self.context_stats['mean']:.0f} MW, ranging from {self.context_stats['min']:.0f} to {self.context_stats['max']:.0f} MW.

What will the load values be for the next {horizon} hours?

Answer with ONLY {horizon} comma-separated numbers:"""

    def _prompt_cot(self, values: np.ndarray, horizon: int) -> str:
        """Chain-of-Thought: Step-by-step reasoning."""
        recent_24 = values[-24:]
        recent_str = ", ".join([f"{v:.0f}" for v in recent_24])
        last_hour = len(values) % 24

        peak_hour = np.argmax(self.context_stats['hourly_avg'])
        trough_hour = np.argmin(self.context_stats['hourly_avg'])

        return f"""You are an expert electricity load forecaster. Let's think step by step.

## Data
Last 24 hourly values: {recent_str}

## Step 1: Current Time Analysis
Last reading is at hour {last_hour}. Next {horizon} hours will be: {', '.join([str((last_hour + i + 1) % 24) for i in range(min(8, horizon))])}...

## Step 2: Recent Trend
Last 5 values: {', '.join([f'{v:.0f}' for v in values[-5:]])}
The trend appears to be {self.context_stats['trend']}.

## Step 3: Daily Pattern
- Peak hour: {peak_hour}:00 ({self.context_stats['hourly_avg'][peak_hour]:.0f} MW avg)
- Trough hour: {trough_hour}:00 ({self.context_stats['hourly_avg'][trough_hour]:.0f} MW avg)

## Step 4: Generate Predictions
Combining trend with daily pattern for each upcoming hour...

Output ONLY {horizon} comma-separated numbers:"""

    def _prompt_fewshot(self, values: np.ndarray, horizon: int) -> str:
        """Few-Shot: Learning from examples."""
        prompt = "Forecast hourly electricity load based on these examples:\n\n"

        for i, ex in enumerate(self.examples[:3], 1):
            ctx = ", ".join([f"{v:.0f}" for v in ex['context']])
            tgt = ", ".join([f"{v:.0f}" for v in ex['target'][:horizon]])
            prompt += f"Example {i}:\nInput (24h): {ctx}\nOutput ({horizon}h): {tgt}\n\n"

        recent = ", ".join([f"{v:.0f}" for v in values[-24:]])
        prompt += f"Now predict:\nInput (24h): {recent}\nOutput ({horizon}h):"

        return prompt

    def _prompt_natural_language(self, values: np.ndarray, horizon: int) -> str:
        """Natural Language: Describe trends in text."""
        # Paraphrase recent values
        recent = values[-36:]
        descriptions = []

        for i in range(0, len(recent) - 3, 3):
            chunk = recent[i:i+4]
            start_val, end_val = chunk[0], chunk[-1]
            diff = end_val - start_val

            if abs(diff / start_val * 100) < 2:
                descriptions.append(f"stays around {end_val:.0f}")
            elif diff > 0:
                descriptions.append(f"rises to {end_val:.0f}")
            else:
                descriptions.append(f"drops to {end_val:.0f}")

        paraphrase = ", then ".join(descriptions[-10:])
        recent_str = ", ".join([f"{v:.0f}" for v in values[-12:]])

        return f"""Electricity Load Forecasting

Recent pattern described: The load {paraphrase}

Last 12 hourly values: {recent_str}

Typical behavior:
- Morning peak: 7-9 AM
- Evening peak: 6-9 PM
- Lowest: 2-5 AM
- Average: {self.context_stats['mean']:.0f} MW

Predict the next {horizon} hourly values.
Output ONLY {horizon} comma-separated numbers:"""

    def _prompt_expert(self, values: np.ndarray, horizon: int) -> str:
        """Expert: Domain expert persona."""
        values_str = ", ".join([f"{v:.1f}" for v in values[-100:]])

        return f"""You are Dr. Sarah Chen, a senior power systems analyst with 20 years of experience in electricity load forecasting. You've developed forecasting models used by major grid operators.

## Load Data (Hourly, MW)
{values_str}

## Your Expert Framework
1. Diurnal patterns: Morning (7-9 AM) and evening (6-9 PM) peaks
2. Base load: Nighttime industrial consumption
3. Weather sensitivity: Temperature-driven HVAC
4. Day-of-week effects: Weekday vs weekend

## Statistics
Mean: {self.context_stats['mean']:.0f} MW | Range: {self.context_stats['min']:.0f}-{self.context_stats['max']:.0f} MW

Provide your expert forecast for the next {horizon} hours.
Output ONLY {horizon} comma-separated numbers:"""

    def _prompt_patchinstruct(self, values: np.ndarray, horizon: int) -> str:
        """PatchInstruct: Token-efficient patch-based prompting."""
        # Create patches (6-hour summaries)
        patches = []
        for i in range(0, len(values) - 6, 6):
            patch = values[i:i+6]
            patches.append({
                'mean': np.mean(patch),
                'trend': 'up' if patch[-1] > patch[0] else 'down' if patch[-1] < patch[0] else 'flat'
            })

        # Summarize recent patches
        patch_summary = "Recent 6-hour blocks: "
        for i, p in enumerate(patches[-8:], 1):
            patch_summary += f"[{p['mean']:.0f},{p['trend']}] "

        recent_str = ", ".join([f"{v:.1f}" for v in values[-24:]])

        return f"""Electricity load forecasting with compressed history.

{patch_summary}

Recent 24 hourly values: {recent_str}

Statistics: mean={self.context_stats['mean']:.0f}, range=[{self.context_stats['min']:.0f}-{self.context_stats['max']:.0f}]

Predict next {horizon} hours. Output ONLY {horizon} comma-separated numbers:"""

    def _prompt_extknowledge(self, values: np.ndarray, horizon: int) -> str:
        """External Knowledge: Domain knowledge enhanced."""
        peak_hour = np.argmax(self.context_stats['hourly_avg'])
        trough_hour = np.argmin(self.context_stats['hourly_avg'])

        recent_str = ", ".join([f"{v:.1f}" for v in values[-50:]])

        return f"""## Domain Knowledge: Electricity Load Patterns

### Daily Patterns
- Early morning (00-05): Low base load
- Morning ramp (05-09): Rapid increase
- Morning peak (07-09): First peak
- Midday (09-17): Stable commercial load
- Evening peak (17-21): Highest demand
- Night decline (21-00): Gradual decrease

### This Dataset Statistics
- Mean: {self.context_stats['mean']:.0f} MW
- Range: {self.context_stats['min']:.0f} - {self.context_stats['max']:.0f} MW
- Peak hour: {peak_hour}:00 ({self.context_stats['hourly_avg'][peak_hour]:.0f} MW)
- Trough hour: {trough_hour}:00 ({self.context_stats['hourly_avg'][trough_hour]:.0f} MW)

## Recent Data
{recent_str}

## Task
Predict the next {horizon} hourly load values.
Output ONLY {horizon} comma-separated numbers:"""

    def _parse_response(self, response: str, horizon: int) -> np.ndarray:
        """Parse numerical predictions from LLM response."""
        numbers = re.findall(r'[\d]+\.?[\d]*', response)

        predictions = []
        for num in numbers[:horizon]:
            try:
                val = float(num)
                # Sanity check
                if self.context_stats['min'] * 0.3 <= val <= self.context_stats['max'] * 2:
                    predictions.append(val)
            except ValueError:
                continue

        # Pad with mean if needed
        while len(predictions) < horizon:
            predictions.append(self.context_stats['mean'])

        return np.array(predictions[:horizon])

    def predict(self, context: pd.DataFrame, horizon: int = 24) -> np.ndarray:
        """
        Generate forecasts.

        Args:
            context: Historical data with 'load' column
            horizon: Number of hours to forecast

        Returns:
            Array of predictions

        Note: Token usage and costs are accumulated in self.usage_stats.
        Access via get_usage_stats() after prediction.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        start_time = time.time()
        values = context['load'].values

        prompt = self._build_prompt(values, horizon)

        all_predictions = []

        for i in range(self.num_samples):
            try:
                # LLM returns LLMResponse with usage stats
                llm_response: LLMResponse = self.client.generate(prompt, max_tokens=1024)

                # Parse the content (text) from the response
                predictions = self._parse_response(llm_response.content, horizon)
                all_predictions.append(predictions)

                # Accumulate usage stats for this prediction
                self.usage_stats['total_input_tokens'] += llm_response.input_tokens
                self.usage_stats['total_output_tokens'] += llm_response.output_tokens
                self.usage_stats['total_tokens'] += llm_response.total_tokens
                self.usage_stats['total_cost_usd'] += llm_response.cost_usd
                self.usage_stats['call_count'] += 1

            except Exception as e:
                print(f"  Sample {i+1} error: {e}")
                continue

        self.inference_time = time.time() - start_time
        self.usage_stats['total_execution_time'] += self.inference_time
        self.usage_stats['provider'] = self.client.provider if self.client else ''
        self.usage_stats['model'] = self.llm_name

        if not all_predictions:
            print(f"Warning: No valid predictions from {self.name}. Using baseline.")
            return np.full(horizon, self.context_stats['mean'])

        return np.median(np.array(all_predictions), axis=0)

    def get_usage_stats(self) -> Dict[str, Any]:
        """
        Get accumulated usage statistics for this forecaster.

        Returns:
            Dictionary with token counts, costs, and execution time
        """
        return {
            'model': self.usage_stats['model'],
            'provider': self.usage_stats['provider'],
            'strategy': self.strategy,
            'call_count': self.usage_stats['call_count'],
            'input_tokens': self.usage_stats['total_input_tokens'],
            'output_tokens': self.usage_stats['total_output_tokens'],
            'total_tokens': self.usage_stats['total_tokens'],
            'cost_usd': self.usage_stats['total_cost_usd'],
            'execution_time_sec': self.usage_stats['total_execution_time'],
            'avg_tokens_per_call': (
                self.usage_stats['total_tokens'] / self.usage_stats['call_count']
                if self.usage_stats['call_count'] > 0 else 0
            ),
            'avg_cost_per_call': (
                self.usage_stats['total_cost_usd'] / self.usage_stats['call_count']
                if self.usage_stats['call_count'] > 0 else 0
            )
        }

    def reset_usage_stats(self):
        """Reset usage statistics (useful for per-utility tracking)."""
        self.usage_stats = {
            'total_input_tokens': 0,
            'total_output_tokens': 0,
            'total_tokens': 0,
            'total_cost_usd': 0.0,
            'call_count': 0,
            'total_execution_time': 0.0,
            'provider': self.usage_stats.get('provider', ''),
            'model': self.usage_stats.get('model', '')
        }

    def get_config(self) -> Dict[str, Any]:
        """
        Get model configuration for saving/recreating the model.

        For LLM-based models, this includes:
        - LLM backend (gpt-5.2, claude-opus, etc.)
        - Prompting strategy (llmtime, cot, etc.)
        - Hyperparameters (temperature, num_samples, etc.)
        - Context statistics (for reconstruction)

        Returns:
            Configuration dictionary that can be used to recreate this forecaster
        """
        return {
            'class': 'UnifiedLLMForecaster',
            'model_type': 'llm',
            'name': self.name,
            'llm': self.llm_name,
            'strategy': self.strategy,
            'temperature': self.temperature,
            'max_context_values': self.max_context_values,
            'num_samples': self.num_samples,
            'provider': self.usage_stats.get('provider', ''),
            'context_stats': self.context_stats,  # Save computed stats for consistency
            'is_fitted': self.is_fitted
        }


def create_forecaster(llm: str, strategy: str, **kwargs) -> UnifiedLLMForecaster:
    """
    Factory function to create a forecaster.

    Args:
        llm: LLM backend name
        strategy: Prompting strategy name
        **kwargs: Additional arguments

    Returns:
        UnifiedLLMForecaster instance
    """
    return UnifiedLLMForecaster(llm=llm, strategy=strategy, **kwargs)
