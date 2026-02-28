"""
Unified LLM Client

A unified interface for calling different LLM providers:
- OpenAI (GPT-3.5, GPT-4, GPT-4o)
- Anthropic (Claude Sonnet, Haiku, Opus)
- Google (Gemini Flash, Pro)

This allows the same forecasting approach to be used with any LLM backend.
"""

import os
from typing import Optional, Dict, Any
from abc import ABC, abstractmethod


class LLMResponse:
    """Container for LLM response with usage statistics."""

    def __init__(
        self,
        content: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int = 0,
        cost_usd: float = 0.0,
        model: str = "",
        provider: str = ""
    ):
        self.content = content
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.total_tokens = total_tokens or (input_tokens + output_tokens)
        self.cost_usd = cost_usd
        self.model = model
        self.provider = provider

    def to_dict(self) -> Dict[str, Any]:
        return {
            'content': self.content,
            'input_tokens': self.input_tokens,
            'output_tokens': self.output_tokens,
            'total_tokens': self.total_tokens,
            'cost_usd': self.cost_usd,
            'model': self.model,
            'provider': self.provider
        }


# Pricing per 1M tokens (approximate as of 2025)
LLM_PRICING = {
    # OpenAI
    'gpt-5.2': {'input': 15.0, 'output': 60.0},
    'gpt-5-mini': {'input': 3.0, 'output': 12.0},
    'gpt-5-nano': {'input': 0.5, 'output': 2.0},
    'gpt-4.1': {'input': 10.0, 'output': 30.0},
    'gpt-4.1-mini': {'input': 2.0, 'output': 8.0},
    'o4-mini': {'input': 5.0, 'output': 20.0},
    'o3': {'input': 20.0, 'output': 80.0},
    'o3-mini': {'input': 3.0, 'output': 12.0},
    # Anthropic
    'claude-opus': {'input': 15.0, 'output': 75.0},
    'claude-sonnet': {'input': 3.0, 'output': 15.0},
    'claude-haiku': {'input': 0.25, 'output': 1.25},
    # Google (free tier has limits, paid tier pricing)
    'gemini-2.5-flash': {'input': 0.075, 'output': 0.30},
    'gemini-2.5-pro': {'input': 1.25, 'output': 5.0},
    # Groq (very cheap)
    'llama-4-maverick': {'input': 0.05, 'output': 0.10},
    'llama-4-scout': {'input': 0.02, 'output': 0.05},
}


def calculate_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate cost in USD based on token usage."""
    # Find matching pricing
    pricing = None
    for key, price in LLM_PRICING.items():
        if key in model_name.lower():
            pricing = price
            break

    if pricing is None:
        return 0.0

    # Cost = (tokens / 1M) * price_per_1M
    input_cost = (input_tokens / 1_000_000) * pricing['input']
    output_cost = (output_tokens / 1_000_000) * pricing['output']

    return input_cost + output_cost


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients."""

    def __init__(self, model_id: str, temperature: float = 0.3):
        self.model_id = model_id
        self.temperature = temperature
        # Track cumulative usage
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0
        self.call_count = 0

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 1024) -> LLMResponse:
        """Generate a response from the LLM. Returns LLMResponse with usage stats."""
        pass

    @property
    @abstractmethod
    def provider(self) -> str:
        """Return the provider name."""
        pass

    def get_usage_stats(self) -> Dict[str, Any]:
        """Get cumulative usage statistics."""
        return {
            'provider': self.provider,
            'model': self.model_id,
            'call_count': self.call_count,
            'total_input_tokens': self.total_input_tokens,
            'total_output_tokens': self.total_output_tokens,
            'total_tokens': self.total_input_tokens + self.total_output_tokens,
            'total_cost_usd': self.total_cost_usd
        }

    def _update_usage(self, input_tokens: int, output_tokens: int, cost: float):
        """Update cumulative usage statistics."""
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_cost_usd += cost
        self.call_count += 1


class OpenAIClient(BaseLLMClient):
    """OpenAI GPT client."""

    MODELS = {
        # Latest GPT-5 models (2025)
        'gpt-5.2': 'gpt-5.2',                  # GPT-5.2 - Latest flagship
        'gpt-5.2-pro': 'gpt-5.2-pro',          # GPT-5.2 Pro - Smarter responses
        'gpt-5': 'gpt-5',                      # GPT-5 - Previous flagship
        'gpt-5-mini': 'gpt-5-mini',            # GPT-5 mini - Fast & cost-efficient
        'gpt-5-nano': 'gpt-5-nano',            # GPT-5 nano - Fastest
        # GPT-4.1 models (non-reasoning)
        'gpt-4.1': 'gpt-4.1',                  # GPT-4.1 - Smartest non-reasoning
        'gpt-4.1-mini': 'gpt-4.1-mini',        # GPT-4.1 mini - Faster
        'gpt-4.1-nano': 'gpt-4.1-nano',        # GPT-4.1 nano - Fastest
        # Reasoning models (o-series)
        'o4-mini': 'o4-mini',                  # O4-mini - Fast reasoning
        'o3': 'o3',                            # O3 - Complex reasoning
        'o3-mini': 'o3-mini',                  # O3 mini - Small reasoning
        'o3-pro': 'o3-pro',                    # O3 Pro - More compute
        # Legacy (still available)
        'gpt-4o': 'gpt-4o',                    # GPT-4o - Fast, flexible
        'gpt-4o-mini': 'gpt-4o-mini',          # GPT-4o mini
        'gpt-4-turbo': 'gpt-4-turbo',
        'gpt-4': 'gpt-4',
        'gpt-3.5': 'gpt-3.5-turbo',
    }

    def __init__(self, model: str = 'gpt-3.5', temperature: float = 0.3):
        model_id = self.MODELS.get(model, model)
        super().__init__(model_id, temperature)

        api_key = os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set")

        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
        self.model_name = model

    @property
    def provider(self) -> str:
        return "OpenAI"

    def generate(self, prompt: str, max_tokens: int = 1024) -> LLMResponse:
        # Check if this is a reasoning model (o-series: o1, o3, o4)
        is_reasoning_model = any(self.model_id.lower().startswith(x) for x in ['o1', 'o3', 'o4'])

        # Check if model uses newer API (max_completion_tokens instead of max_tokens)
        # GPT-5.x and o-series models use the newer parameter
        uses_new_api = is_reasoning_model or self.model_id.lower().startswith('gpt-5')

        # GPT-5-mini only supports temperature=1.0 (default)
        is_gpt5_mini = 'gpt-5-mini' in self.model_id.lower() or 'gpt-5-nano' in self.model_id.lower()

        if is_reasoning_model:
            # Reasoning models: no temperature, no system message, use max_completion_tokens
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "user", "content": f"You are an expert time series forecaster. {prompt}"}
                ],
                max_completion_tokens=max_tokens
            )
        elif is_gpt5_mini:
            # GPT-5-mini/nano: no temperature support, only default (1.0)
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": "You are an expert time series forecaster. Respond only with numerical predictions when asked."},
                    {"role": "user", "content": prompt}
                ],
                max_completion_tokens=max_tokens
            )
        elif uses_new_api:
            # GPT-5.x models (except mini/nano): use max_completion_tokens, allow temperature
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": "You are an expert time series forecaster. Respond only with numerical predictions when asked."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_completion_tokens=max_tokens
            )
        else:
            # Legacy GPT models (GPT-4.x, GPT-3.5, etc.) - use max_tokens
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": "You are an expert time series forecaster. Respond only with numerical predictions when asked."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=max_tokens
            )

        # Extract token usage
        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0
        cost = calculate_cost(self.model_name, input_tokens, output_tokens)

        # Update cumulative stats
        self._update_usage(input_tokens, output_tokens, cost)

        return LLMResponse(
            content=response.choices[0].message.content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            model=self.model_name,
            provider=self.provider
        )


class AnthropicClient(BaseLLMClient):
    """Anthropic Claude client."""

    MODELS = {
        # Latest Claude 4.5 models (2025)
        'claude-opus-4.5': 'claude-opus-4-5-20251101',      # Claude Opus 4.5 - Most capable
        'claude-sonnet-4.5': 'claude-sonnet-4-5-20250929',  # Claude Sonnet 4.5
        'claude-haiku-4.5': 'claude-haiku-4-5-20251001',    # Claude Haiku 4.5 - Fast & cheap
        'claude-opus': 'claude-opus-4-5-20251101',          # Alias to latest
        'claude-sonnet': 'claude-sonnet-4-5-20250929',      # Alias to latest
        'claude-haiku': 'claude-haiku-4-5-20251001',        # Alias to latest
        'opus': 'claude-opus-4-5-20251101',
        'sonnet': 'claude-sonnet-4-5-20250929',
        'haiku': 'claude-haiku-4-5-20251001',
        # Claude 4 (previous)
        'claude-opus-4': 'claude-opus-4-20250514',
        'claude-sonnet-4': 'claude-sonnet-4-20250514',
    }

    def __init__(self, model: str = 'sonnet', temperature: float = 0.3):
        model_id = self.MODELS.get(model, model)
        super().__init__(model_id, temperature)

        api_key = os.environ.get('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not set")

        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model_name = model

    @property
    def provider(self) -> str:
        return "Anthropic"

    def generate(self, prompt: str, max_tokens: int = 1024) -> LLMResponse:
        message = self.client.messages.create(
            model=self.model_id,
            max_tokens=max_tokens,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}]
        )

        # Extract token usage from Anthropic response
        input_tokens = message.usage.input_tokens if message.usage else 0
        output_tokens = message.usage.output_tokens if message.usage else 0
        cost = calculate_cost(self.model_name, input_tokens, output_tokens)

        # Update cumulative stats
        self._update_usage(input_tokens, output_tokens, cost)

        return LLMResponse(
            content=message.content[0].text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            model=self.model_name,
            provider=self.provider
        )


class GeminiClient(BaseLLMClient):
    """Google Gemini client with rate limiting for free tier."""

    MODELS = {
        # Gemini 2.5 (Latest available 2025)
        'gemini-2.5-pro': 'gemini-2.5-pro-preview-05-06',  # Advanced thinking/reasoning
        'gemini-2.5-flash': 'gemini-2.5-flash-preview-05-20',  # Best price-performance
        'gemini-2.5-flash-lite': 'gemini-2.5-flash-lite',  # Ultra fast, cost-efficient
        # Aliases
        'gemini-pro': 'gemini-2.5-pro-preview-05-06',      # Alias to latest pro
        'gemini-flash': 'gemini-2.5-flash-preview-05-20',  # Alias to latest flash
        'pro': 'gemini-2.5-pro-preview-05-06',
        'flash': 'gemini-2.5-flash-preview-05-20',
    }

    # Rate limiting for free tier
    _last_request_time = 0
    _min_request_interval = 3.0  # 3 seconds between requests (20/min limit)

    def __init__(self, model: str = 'flash', temperature: float = 0.3):
        model_id = self.MODELS.get(model, model)
        super().__init__(model_id, temperature)

        api_key = os.environ.get('GOOGLE_API_KEY') or os.environ.get('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not set")

        import google.generativeai as genai
        genai.configure(api_key=api_key)
        self.client = genai.GenerativeModel(model_id)
        self.model_name = model

    @property
    def provider(self) -> str:
        return "Google"

    def generate(self, prompt: str, max_tokens: int = 1024) -> LLMResponse:
        import time

        # Rate limiting: wait between requests
        current_time = time.time()
        time_since_last = current_time - GeminiClient._last_request_time
        if time_since_last < GeminiClient._min_request_interval:
            time.sleep(GeminiClient._min_request_interval - time_since_last)

        # Retry logic for rate limits
        max_retries = 3
        for attempt in range(max_retries):
            try:
                GeminiClient._last_request_time = time.time()
                response = self.client.generate_content(
                    prompt,
                    generation_config={
                        'temperature': self.temperature,
                        'max_output_tokens': max_tokens,
                    }
                )

                # Gemini provides usage metadata
                input_tokens = 0
                output_tokens = 0
                if hasattr(response, 'usage_metadata') and response.usage_metadata:
                    input_tokens = getattr(response.usage_metadata, 'prompt_token_count', 0)
                    output_tokens = getattr(response.usage_metadata, 'candidates_token_count', 0)

                cost = calculate_cost(self.model_name, input_tokens, output_tokens)
                self._update_usage(input_tokens, output_tokens, cost)

                return LLMResponse(
                    content=response.text,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=cost,
                    model=self.model_name,
                    provider=self.provider
                )
            except Exception as e:
                if '429' in str(e) and attempt < max_retries - 1:
                    wait_time = 30 * (attempt + 1)  # 30s, 60s, 90s
                    print(f"Gemini rate limit hit, waiting {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise


class GroqClient(BaseLLMClient):
    """Groq client for LLaMA models with ultra-fast inference."""

    MODELS = {
        # LLaMA 4 (Latest 2025)
        'llama-4-maverick': 'meta-llama/llama-4-maverick-17b-128e-instruct',
        'llama-4-scout': 'meta-llama/llama-4-scout-17b-16e-instruct',
        # LLaMA 3.3
        'llama-3.3-70b': 'llama-3.3-70b-versatile',
        # Aliases
        'maverick': 'meta-llama/llama-4-maverick-17b-128e-instruct',
        'scout': 'meta-llama/llama-4-scout-17b-16e-instruct',
    }

    def __init__(self, model: str = 'llama-4-maverick', temperature: float = 0.3):
        model_id = self.MODELS.get(model, model)
        super().__init__(model_id, temperature)

        api_key = os.environ.get('GROQ_API_KEY')
        if not api_key:
            raise ValueError("GROQ_API_KEY not set")

        from groq import Groq
        self.client = Groq(api_key=api_key)
        self.model_name = model

    @property
    def provider(self) -> str:
        return "Groq"

    def generate(self, prompt: str, max_tokens: int = 1024) -> LLMResponse:
        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": "You are an expert time series forecaster. Respond only with numerical predictions when asked."},
                {"role": "user", "content": prompt}
            ],
            temperature=self.temperature,
            max_tokens=max_tokens
        )

        # Extract token usage from Groq response
        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0
        cost = calculate_cost(self.model_name, input_tokens, output_tokens)

        # Update cumulative stats
        self._update_usage(input_tokens, output_tokens, cost)

        return LLMResponse(
            content=response.choices[0].message.content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            model=self.model_name,
            provider=self.provider
        )


def get_llm_client(provider: str, model: str, temperature: float = 0.3) -> BaseLLMClient:
    """
    Factory function to get the appropriate LLM client.

    Args:
        provider: 'openai', 'anthropic', 'google', or 'groq'
        model: Model name (e.g., 'gpt-4', 'sonnet', 'flash', 'maverick')
        temperature: Sampling temperature

    Returns:
        LLM client instance
    """
    provider = provider.lower()

    if provider in ['openai', 'gpt']:
        return OpenAIClient(model=model, temperature=temperature)
    elif provider in ['anthropic', 'claude']:
        return AnthropicClient(model=model, temperature=temperature)
    elif provider in ['google', 'gemini']:
        return GeminiClient(model=model, temperature=temperature)
    elif provider in ['groq', 'llama', 'meta']:
        return GroqClient(model=model, temperature=temperature)
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'openai', 'anthropic', 'google', or 'groq'")


# Mapping of short names to (provider, model) tuples
LLM_CONFIGS = {
    # OpenAI - GPT-5 Series (Latest 2025)
    'gpt-5.2': ('openai', 'gpt-5.2'),          # GPT-5.2 - Latest flagship
    'gpt-5.2-pro': ('openai', 'gpt-5.2-pro'),  # GPT-5.2 Pro - Smarter
    'gpt-5': ('openai', 'gpt-5'),              # GPT-5
    'gpt-5-mini': ('openai', 'gpt-5-mini'),    # GPT-5 mini - Fast & cheap
    'gpt-5-nano': ('openai', 'gpt-5-nano'),    # GPT-5 nano - Fastest
    # OpenAI - GPT-4.1 (Non-reasoning)
    'gpt-4.1': ('openai', 'gpt-4.1'),          # Smartest non-reasoning
    'gpt-4.1-mini': ('openai', 'gpt-4.1-mini'),
    # OpenAI - Reasoning Models
    'o4-mini': ('openai', 'o4-mini'),          # Fast reasoning
    'o3': ('openai', 'o3'),                    # Complex reasoning
    'o3-mini': ('openai', 'o3-mini'),          # Small reasoning
    'o3-pro': ('openai', 'o3-pro'),            # More compute
    # OpenAI - Legacy
    'gpt-4o': ('openai', 'gpt-4o'),
    'gpt-4o-mini': ('openai', 'gpt-4o-mini'),
    'gpt-4': ('openai', 'gpt-4'),
    'gpt-3.5': ('openai', 'gpt-3.5'),

    # Anthropic - Claude 4.5 (Latest 2025)
    'claude-opus': ('anthropic', 'opus'),          # Claude Opus 4.5 (latest)
    'claude-sonnet': ('anthropic', 'sonnet'),      # Claude Sonnet 4.5 (latest)
    'claude-haiku': ('anthropic', 'haiku'),        # Claude Haiku 4.5 (fast & cheap)
    'claude-opus-4.5': ('anthropic', 'claude-opus-4.5'),
    'claude-sonnet-4.5': ('anthropic', 'claude-sonnet-4.5'),
    'claude-haiku-4.5': ('anthropic', 'claude-haiku-4.5'),

    # Google - Gemini 2.5 (Latest available 2025)
    'gemini-2.5-pro': ('google', 'gemini-2.5-pro'),  # Gemini 2.5 Pro - Thinking model
    'gemini-2.5-flash': ('google', 'gemini-2.5-flash'),  # Gemini 2.5 Flash - Price-perf
    'gemini-flash': ('google', 'flash'),       # Alias to latest flash
    'gemini-pro': ('google', 'pro'),           # Alias to latest pro

    # Groq - LLaMA 4 (Open Source, Latest 2025)
    'llama-4-maverick': ('groq', 'llama-4-maverick'),  # LLaMA 4 Maverick - Most capable
    'llama-4-scout': ('groq', 'llama-4-scout'),        # LLaMA 4 Scout - Efficient
    'llama-3.3-70b': ('groq', 'llama-3.3-70b'),        # LLaMA 3.3 70B
}


def get_llm_client_by_name(name: str, temperature: float = 0.3) -> BaseLLMClient:
    """
    Get LLM client by short name.

    Args:
        name: Short name like 'gpt-4', 'claude-sonnet', 'gemini-flash'
        temperature: Sampling temperature

    Returns:
        LLM client instance
    """
    if name not in LLM_CONFIGS:
        raise ValueError(f"Unknown LLM: {name}. Available: {list(LLM_CONFIGS.keys())}")

    provider, model = LLM_CONFIGS[name]
    return get_llm_client(provider, model, temperature)
