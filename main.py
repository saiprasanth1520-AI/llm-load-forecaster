#!/usr/bin/env python3
"""
LLM-Based Load Forecasting Pipeline

Comprehensive comparison of LLM-based time series forecasting approaches:
- Multiple LLM backends: OpenAI GPT-5, Anthropic Claude 4.5, Google Gemini 3, Meta LLaMA 4
- Multiple prompting strategies: LLMTime, PromptCast, CoT, Few-Shot, NL, Expert, PatchInstruct, ExtKnowledge
- Foundation models (for comparison): Chronos, Moirai, TimesFM, Lag-LLaMA, TTM, Time-LLM

Usage:
    python main.py                        # Run default models
    python main.py --models all           # Run ALL models
    python main.py --list-models          # Show available models

============================================================================
KEY ASSUMPTIONS (as required by challenge)
============================================================================
1. LLM AS PRIMARY MODEL: The forecasting is done primarily using LLMs with
   various prompting strategies. Foundation models are included for comparison
   purposes only. The LLM receives historical load data and generates forecasts.

2. 24-HOUR FORECAST HORIZON: We generate hourly point forecasts for the next
   24 hours as specified in the challenge requirements.

3. DATA LEAKAGE PREVENTION:
   - Strict temporal train/validation/test split (no random shuffling)
   - Scaler (StandardScaler) fitted ONLY on training data
   - Walk-forward validation uses only past data for each window
   - No future information is used in feature engineering

4. EVALUATION APPROACHES (both implemented):
   - Simple Holdout: Basic out-of-sample check with last 24 hours (as requested)
   - Walk-Forward: Robust evaluation with 9 windows for statistical significance

5. API KEY SECURITY: All API keys are loaded from environment variables,
   never hardcoded. Use .env file for local development.

6. REPRODUCIBILITY: Random seeds are not explicitly set for LLM calls as
   LLM outputs have inherent randomness. Foundation models use default seeds.
============================================================================
"""

import argparse
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
import time
from datetime import datetime
from typing import List, Dict, Optional, Any

warnings.filterwarnings('ignore')

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from data_preprocessing import DataPreprocessor
from evaluation import ForecastEvaluator
from forecasters.base_forecaster import BestModelRegistry


def load_forecasters(models_to_run: List[str]) -> Dict:
    """Load requested forecasting models."""

    # Import forecasters
    from forecasters.chronos_forecaster import ChronosForecaster
    from forecasters.moirai_forecaster import MoiraiForecaster, TimesFMForecaster
    from forecasters.lagllama_forecaster import LagLlamaForecaster
    from forecasters.ttm_forecaster import TTMForecaster, TTMFinetunedForecaster
    from forecasters.timellm_forecaster import TimeLLMForecaster, TimeLLMLightForecaster
    from forecasters.timegpt_forecaster import TimeGPTForecaster
    from forecasters.unified_llm_forecaster import UnifiedLLMForecaster
    from forecasters.statistical_forecaster import (
        SARIMAForecaster, ProphetForecaster, NaiveForecaster
    )

    # =========================================================================
    # LLM CONFIGURATIONS (Latest Models - 2025)
    # =========================================================================
    # LLM backends available
    LLMS = {
        # OpenAI - GPT-5 Series (Latest 2025)
        'gpt-5.2': 'OPENAI_API_KEY',          # GPT-5.2 (latest flagship)
        'o4-mini': 'OPENAI_API_KEY',          # O4-mini (fast reasoning)
        # Anthropic - Claude 4.5
        'claude-opus': 'ANTHROPIC_API_KEY',   # Claude Opus 4.5
        'claude-sonnet': 'ANTHROPIC_API_KEY', # Claude Sonnet 4.5
        'claude-haiku': 'ANTHROPIC_API_KEY',  # Claude Haiku 4.5 (fast & cheap)
        # Google - Gemini 2.5 (Latest available 2025)
        'gemini-2.5-flash': 'GOOGLE_API_KEY', # Gemini 2.5 Flash (price-perf)
        'gemini-2.5-pro': 'GOOGLE_API_KEY',   # Gemini 2.5 Pro (thinking model)
        # Groq - LLaMA 4 (Open Source)
        'llama-4-maverick': 'GROQ_API_KEY',   # LLaMA 4 Maverick (most capable)
        'llama-4-scout': 'GROQ_API_KEY',      # LLaMA 4 Scout (efficient)
    }

    # Prompting strategies
    STRATEGIES = ['llmtime', 'promptcast', 'cot', 'fewshot', 'nl', 'expert', 'patchinstruct', 'extknowledge']

    # =========================================================================
    # BUILD AVAILABLE MODELS DICTIONARY
    # =========================================================================
    available_forecasters = {}

    # --- Foundation Models (No API required) ---
    available_forecasters['chronos'] = lambda: ChronosForecaster(model_size='small')
    available_forecasters['chronos-tiny'] = lambda: ChronosForecaster(model_size='tiny')
    available_forecasters['chronos-base'] = lambda: ChronosForecaster(model_size='base')
    available_forecasters['moirai'] = lambda: MoiraiForecaster(model_size='small')
    available_forecasters['timesfm'] = lambda: TimesFMForecaster(version='1.0')
    available_forecasters['timesfm-2.0'] = lambda: TimesFMForecaster(version='2.0')
    available_forecasters['lag-llama'] = lambda: LagLlamaForecaster()
    available_forecasters['ttm'] = lambda: TTMForecaster(model_variant='ttm-r1')
    available_forecasters['ttm-r2'] = lambda: TTMForecaster(model_variant='ttm-r2')
    available_forecasters['ttm-finetuned'] = lambda: TTMFinetunedForecaster(model_variant='ttm-r1')
    available_forecasters['time-llm'] = lambda: TimeLLMForecaster(llm_backbone='gpt2')
    available_forecasters['time-llm-bert'] = lambda: TimeLLMForecaster(llm_backbone='bert')
    available_forecasters['time-llm-light'] = lambda: TimeLLMLightForecaster()

    # --- TimeGPT (Nixtla API) ---
    available_forecasters['timegpt'] = lambda: TimeGPTForecaster()

    # --- Unified LLM Forecasters (LLM + Strategy combinations) ---
    for llm in LLMS.keys():
        for strategy in STRATEGIES:
            key = f"{strategy}-{llm}"
            # Use fewer samples for faster runs (1 for Gemini due to rate limits, 2 for others)
            samples = 1 if 'gemini' in llm else 2
            available_forecasters[key] = lambda l=llm, s=strategy, n=samples: UnifiedLLMForecaster(
                llm=l, strategy=s, num_samples=n
            )

    # --- Statistical Baselines (Optional - disabled by default) ---
    # Uncomment if you want to include baselines for comparison
    # available_forecasters['sarima'] = lambda: SARIMAForecaster(auto_order=False)
    # available_forecasters['prophet'] = lambda: ProphetForecaster()
    # available_forecasters['naive-seasonal'] = lambda: NaiveForecaster(method='seasonal')

    # =========================================================================
    # CHECK API KEYS
    # =========================================================================
    api_keys = {
        'OPENAI_API_KEY': bool(os.environ.get('OPENAI_API_KEY')),
        'ANTHROPIC_API_KEY': bool(os.environ.get('ANTHROPIC_API_KEY')),
        'GOOGLE_API_KEY': bool(os.environ.get('GOOGLE_API_KEY') or os.environ.get('GEMINI_API_KEY')),
        'GROQ_API_KEY': bool(os.environ.get('GROQ_API_KEY')),
        'NIXTLA_API_KEY': bool(os.environ.get('NIXTLA_API_KEY')),
    }

    print("API Key Status:")
    for key, available in api_keys.items():
        status = "✓ Available" if available else "✗ Not set"
        print(f"  {key}: {status}")
    print()

    # =========================================================================
    # LOAD REQUESTED MODELS
    # =========================================================================
    forecasters = {}

    # Handle 'all' keyword
    if 'all' in [m.lower() for m in models_to_run]:
        models_to_run = list(available_forecasters.keys())

    for model_name in models_to_run:
        model_key = model_name.lower()

        if model_key not in available_forecasters:
            print(f"Warning: Unknown model '{model_name}'. Skipping.")
            continue

        # Check if required API key is available
        required_key = None
        for llm, key in LLMS.items():
            if llm in model_key:
                required_key = key
                break

        if 'timegpt' in model_key:
            required_key = 'NIXTLA_API_KEY'

        if required_key and not api_keys.get(required_key, True):
            print(f"Skipping {model_name} (requires {required_key})")
            continue

        try:
            print(f"Initializing {model_name}...")
            forecasters[model_name] = available_forecasters[model_key]()
        except Exception as e:
            print(f"Error initializing {model_name}: {e}")

    return forecasters


def run_forecasting_pipeline(
    data_dir: str = "data",
    results_dir: str = "results",
    models: Optional[List[str]] = None,
    utilities: Optional[List[str]] = None,
    horizon: int = 24,
    context_length: int = 168
) -> Dict:
    """Run the complete forecasting pipeline."""

    print("=" * 70)
    print("LLM-BASED LOAD FORECASTING PIPELINE")
    print("Comparing LLM Families × Prompting Strategies")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    results_path = Path(results_dir)
    results_path.mkdir(exist_ok=True)

    # =========================================================================
    # STEP 1: DATA PREPROCESSING
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 1: DATA PREPROCESSING")
    print("=" * 70)

    preprocessor = DataPreprocessor(data_dir=data_dir)
    processed_data = preprocessor.process_all_utilities()

    if utilities:
        processed_data = {k: v for k, v in processed_data.items() if k in utilities}

    print(f"\nProcessed {len(processed_data)} utilities")

    # =========================================================================
    # STEP 2: LOAD MODELS
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 2: LOADING MODELS")
    print("=" * 70)

    if models is None:
        # Default: LLM-BASED FORECASTERS ONLY (as required by challenge)
        # 8 Prompting Strategies × 3 LLMs = 24 models
        # NOTE: See README for rationale on model selection
        # - Gemini: Excluded due to free tier rate limits
        # - Maverick: Excluded (Scout is faster with similar performance)
        # - Claude Opus: Excluded (overkill for time series forecasting)
        # - Claude Haiku: Excluded (Sonnet provides best quality/cost balance)
        # - O4-mini: Excluded (reasoning models are overkill for this use case)
        # LLM is the PRIMARY modeling component
        models = [
            # =================================================================
            # LLMTime strategy (text encoding - original LLMTime approach)
            # =================================================================
            'llmtime-gpt-5.2',
            'llmtime-claude-sonnet',
            'llmtime-llama-4-scout',

            # =================================================================
            # PromptCast strategy (QA-style prompting)
            # =================================================================
            'promptcast-gpt-5.2',
            'promptcast-claude-sonnet',
            'promptcast-llama-4-scout',

            # =================================================================
            # Chain-of-Thought strategy (step-by-step reasoning)
            # =================================================================
            'cot-gpt-5.2',
            'cot-claude-sonnet',
            'cot-llama-4-scout',

            # =================================================================
            # Few-Shot strategy (examples in prompt)
            # =================================================================
            'fewshot-gpt-5.2',
            'fewshot-claude-sonnet',
            'fewshot-llama-4-scout',

            # =================================================================
            # Natural Language strategy (descriptive context)
            # =================================================================
            'nl-gpt-5.2',
            'nl-claude-sonnet',
            'nl-llama-4-scout',

            # =================================================================
            # Expert Persona strategy (domain expert role)
            # =================================================================
            'expert-gpt-5.2',
            'expert-claude-sonnet',
            'expert-llama-4-scout',

            # =================================================================
            # PatchInstruct strategy (patch-based, token efficient)
            # =================================================================
            'patchinstruct-gpt-5.2',
            'patchinstruct-claude-sonnet',
            'patchinstruct-llama-4-scout',

            # =================================================================
            # External Knowledge strategy (domain knowledge enhanced)
            # =================================================================
            'extknowledge-gpt-5.2',
            'extknowledge-claude-sonnet',
            'extknowledge-llama-4-scout',
        ]

    forecasters = load_forecasters(models)
    print(f"\nLoaded {len(forecasters)} forecasters")

    # =========================================================================
    # STEP 3: FORECASTING
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 3: GENERATING FORECASTS")
    print("=" * 70)

    evaluator = ForecastEvaluator(results_dir=results_dir)
    all_results = {}

    # =========================================================================
    # BEST MODEL REGISTRY
    # Track the best performing model per utility and overall
    # Save configurations and predictions for deployment
    # =========================================================================
    best_model_registry = BestModelRegistry(results_dir=results_dir)

    # =========================================================================
    # LLM USAGE TRACKING
    # Track input tokens, output tokens, cost, execution time for each LLM call
    # This is critical for understanding LLM costs and performance
    # =========================================================================
    llm_usage_stats: Dict[str, Dict[str, Any]] = {}

    for utility_name, data in processed_data.items():
        print(f"\n{'='*60}")
        print(f"UTILITY: {utility_name.upper()}")
        print("=" * 60)

        train_data = data['train']
        validation_data = data['validation']
        test_data = data['test']  # Simple holdout: 24 hours
        extended_test_data = data.get('extended_test', test_data)  # Walk-forward: ~216 hours

        # Info about both evaluation approaches
        print(f"\n  EVALUATION APPROACHES:")
        print(f"  ├── Simple Holdout:  {len(test_data)} hours (1 window) - Basic as requested")
        print(f"  └── Walk-Forward:    {len(extended_test_data)} hours ({len(extended_test_data)//horizon} windows) - Robust")

        utility_results = {}

        for model_name, forecaster in forecasters.items():
            print(f"\n  [{model_name}]")

            # Reset usage stats for this utility (track per-utility costs)
            if hasattr(forecaster, 'reset_usage_stats'):
                forecaster.reset_usage_stats()

            try:
                # Fit on train + validation data (NO test data - prevents leakage)
                fit_start = time.time()
                training_data = pd.concat([train_data, validation_data], ignore_index=True)
                forecaster.fit(training_data)
                fit_time = time.time() - fit_start

                # =============================================================
                # APPROACH 1: SIMPLE HOLDOUT (Basic - as requested in challenge)
                # Single 24-hour forecast window
                # =============================================================
                context = training_data.tail(context_length)

                pred_start_simple = time.time()
                predictions_simple = forecaster.predict(context, horizon=horizon)
                pred_time_simple = time.time() - pred_start_simple

                # Ensure correct length
                if len(predictions_simple) < horizon:
                    predictions_simple = np.pad(predictions_simple, (0, horizon - len(predictions_simple)), mode='edge')
                predictions_simple = predictions_simple[:horizon]

                actuals_simple = test_data['load'].values[:horizon]

                # Calculate metrics for simple holdout
                metrics_simple = evaluator.calculate_metrics(actuals_simple, predictions_simple)

                # =============================================================
                # APPROACH 2: WALK-FORWARD VALIDATION (Robust evaluation)
                # Multiple 24-hour forecast windows for statistical significance
                # =============================================================
                extended_actuals = extended_test_data['load'].values
                n_windows = len(extended_actuals) // horizon

                all_predictions = []
                all_actuals = []
                pred_start_wf = time.time()

                for window_idx in range(n_windows):
                    window_start = window_idx * horizon
                    window_end = window_start + horizon

                    # Context = train + validation + previously observed test data
                    # This ensures NO data leakage - we never peek at future data
                    if window_idx == 0:
                        context_data = training_data
                    else:
                        observed_test = extended_test_data.iloc[:window_start]
                        context_data = pd.concat([training_data, observed_test], ignore_index=True)

                    context = context_data.tail(context_length)
                    predictions = forecaster.predict(context, horizon=horizon)

                    if len(predictions) < horizon:
                        predictions = np.pad(predictions, (0, horizon - len(predictions)), mode='edge')
                    predictions = predictions[:horizon]

                    actuals = extended_actuals[window_start:window_end]
                    all_predictions.extend(predictions)
                    all_actuals.extend(actuals)

                pred_time_wf = time.time() - pred_start_wf

                all_predictions = np.array(all_predictions)
                all_actuals = np.array(all_actuals)

                # =============================================================
                # STORE BOTH EVALUATION RESULTS
                # =============================================================
                # Store simple holdout in evaluator
                evaluator.evaluate_model(
                    model_name=model_name,
                    actual=actuals_simple,
                    predicted=predictions_simple,
                    utility_name=utility_name,
                    inference_time=pred_time_simple,
                    eval_type='simple'
                )

                # Store walk-forward in evaluator
                evaluator.evaluate_model(
                    model_name=model_name,
                    actual=all_actuals,
                    predicted=all_predictions,
                    utility_name=utility_name,
                    inference_time=pred_time_wf,
                    eval_type='walkforward'
                )

                # Get metrics for printing
                metrics_simple = evaluator.calculate_metrics(actuals_simple, predictions_simple)
                metrics_walkforward = evaluator.calculate_metrics(all_actuals, all_predictions)

                # =============================================================
                # COLLECT LLM USAGE STATISTICS
                # =============================================================
                usage_stats = None
                if hasattr(forecaster, 'get_usage_stats'):
                    usage_stats = forecaster.get_usage_stats()
                    # Store usage stats keyed by model_name + utility
                    usage_key = f"{model_name}_{utility_name}"
                    llm_usage_stats[usage_key] = {
                        **usage_stats,
                        'utility': utility_name,
                        'fit_time_sec': fit_time,
                        'pred_time_simple_sec': pred_time_simple,
                        'pred_time_walkforward_sec': pred_time_wf,
                    }

                # Store both results in utility_results
                utility_results[model_name] = {
                    # Simple holdout results
                    'predictions_simple': predictions_simple,
                    'actuals_simple': actuals_simple,
                    'metrics_simple': metrics_simple,
                    # Walk-forward results
                    'predictions_walkforward': all_predictions,
                    'actuals_walkforward': all_actuals,
                    'metrics_walkforward': metrics_walkforward,
                    # Timing
                    'fit_time': fit_time,
                    'pred_time_simple': pred_time_simple,
                    'pred_time_walkforward': pred_time_wf,
                    'n_windows': n_windows,
                    # LLM Usage (if applicable)
                    'usage_stats': usage_stats,
                }

                # Print BOTH metrics
                print(f"    SIMPLE HOLDOUT ({len(actuals_simple)} pts):  MAE={metrics_simple['mae']:.2f} | MAPE={metrics_simple['mape']:.2f}% | RMSE={metrics_simple['rmse']:.2f}")
                print(f"    WALK-FORWARD ({len(all_actuals)} pts): MAE={metrics_walkforward['mae']:.2f} | MAPE={metrics_walkforward['mape']:.2f}% | RMSE={metrics_walkforward['rmse']:.2f}")

                # Print LLM usage if available
                if usage_stats and usage_stats.get('call_count', 0) > 0:
                    print(f"    LLM USAGE: {usage_stats['input_tokens']:,} in + {usage_stats['output_tokens']:,} out = {usage_stats['total_tokens']:,} tokens | ${usage_stats['cost_usd']:.4f}")

                # =============================================================
                # REGISTER WITH BEST MODEL REGISTRY
                # Track best model per utility for saving
                # =============================================================
                model_config = forecaster.get_config() if hasattr(forecaster, 'get_config') else {'name': model_name}
                best_model_registry.register_result(
                    model_name=model_name,
                    utility_name=utility_name,
                    metrics=metrics_walkforward,  # Use walk-forward for best model selection
                    predictions=all_predictions,
                    actuals=all_actuals,
                    model_config=model_config,
                    eval_type='walkforward'
                )

            except Exception as e:
                print(f"    ERROR: {e}")
                import traceback
                traceback.print_exc()

        all_results[utility_name] = utility_results

    # =========================================================================
    # STEP 4: REPORTS
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 4: GENERATING REPORTS")
    print("=" * 70)

    # Save comparison tables for BOTH evaluation approaches
    print("\n  Saving comparison tables...")

    # All results combined (with model_type column: Foundation/LLM)
    comparison_all = evaluator.get_comparison_table(include_model_type=True)
    comparison_all.to_csv(results_path / 'comparison_table_all.csv', index=False)

    # Simple holdout results
    comparison_simple = evaluator.get_comparison_table(eval_type='simple', include_model_type=True)
    comparison_simple.to_csv(results_path / 'comparison_table_simple_holdout.csv', index=False)
    print(f"    - Simple holdout: {len(comparison_simple)} results")

    # Walk-forward results
    comparison_wf = evaluator.get_comparison_table(eval_type='walkforward', include_model_type=True)
    comparison_wf.to_csv(results_path / 'comparison_table_walkforward.csv', index=False)
    print(f"    - Walk-forward: {len(comparison_wf)} results")

    # Dual comparison (side by side)
    comparison_dual = evaluator.get_comparison_table_dual()
    comparison_dual.to_csv(results_path / 'comparison_table_dual.csv', index=False)
    print(f"    - Dual comparison saved")

    # =========================================================================
    # SAVE BEST MODELS (Per Utility and Overall)
    # =========================================================================
    print("\n  Saving best model configurations...")
    best_model_registry.save_best_models()

    # Comprehensive comparison with rankings (Foundation vs LLM clearly separated)
    evaluator.save_comprehensive_comparison(
        save_path=str(results_path / 'comparison_comprehensive.csv'),
        eval_type='walkforward'
    )
    print(f"    - Comprehensive comparison with rankings saved")

    # Generate report and save JSON
    evaluator.generate_report(save_path=str(results_path / 'report.txt'))
    evaluator.save_results_json(str(results_path / 'results.json'))

    # Save per-utility results (separate CSV and reports for each utility)
    evaluator.save_per_utility_results()

    # Visualizations
    print("\n  Generating visualizations...")

    # =========================================================================
    # PER-UTILITY VISUALIZATIONS
    # =========================================================================
    for utility_name in processed_data.keys():
        try:
            # Get timestamps for both simple and extended test
            simple_timestamps = processed_data[utility_name]['test']['timestamp'].values
            extended_timestamps = processed_data[utility_name]['extended_test']['timestamp'].values

            # Plot for simple holdout (24 hours) - Top 8 models
            evaluator.plot_predictions_comparison(
                utility_name=utility_name,
                timestamps=simple_timestamps[:horizon],
                save_path=str(results_path / f'{utility_name}_predictions_simple.png'),
                eval_type='simple',
                top_n=8
            )

            # Plot for walk-forward (full test period) - Top 8 models
            n_windows = len(extended_timestamps) // horizon
            evaluator.plot_predictions_comparison(
                utility_name=utility_name,
                timestamps=extended_timestamps[:n_windows * horizon],
                save_path=str(results_path / f'{utility_name}_predictions_walkforward.png'),
                eval_type='walkforward',
                top_n=8
            )

            # Error distribution - Top 6 models
            evaluator.plot_error_distribution(
                utility_name=utility_name,
                save_path=str(results_path / f'{utility_name}_errors.png'),
                top_n=6
            )
            print(f"    - {utility_name}: per-utility plots saved")
        except Exception as e:
            print(f"    - {utility_name}: Plot error - {e}")

    # =========================================================================
    # AGGREGATE VISUALIZATIONS (All Models Compared)
    # =========================================================================
    print("\n  Generating aggregate comparison charts...")
    try:
        # Top 15 models bar chart (handles 100+ models gracefully)
        evaluator.plot_metrics_comparison(
            metric='mae',
            save_path=str(results_path / 'comparison_top15_mae.png'),
            top_n=15,
            eval_type='walkforward'
        )
        print(f"    - Top 15 models by MAE saved")

        # Heatmap for top 30 models across utilities
        evaluator.plot_metrics_heatmap(
            metric='mae',
            save_path=str(results_path / 'comparison_heatmap_mae.png'),
            top_n=30,
            eval_type='walkforward'
        )
        print(f"    - Heatmap (top 30 models) saved")

        # Strategy comparison (8 prompting strategies)
        evaluator.plot_strategy_comparison(
            save_path=str(results_path / 'comparison_strategies.png'),
            eval_type='walkforward'
        )
        print(f"    - Strategy comparison saved")

        # LLM backend comparison (12 LLMs)
        evaluator.plot_llm_comparison(
            save_path=str(results_path / 'comparison_llm_backends.png'),
            eval_type='walkforward'
        )
        print(f"    - LLM backend comparison saved")

        # Foundation vs LLM comparison
        evaluator.plot_foundation_vs_llm(
            save_path=str(results_path / 'comparison_foundation_vs_llm.png'),
            eval_type='walkforward'
        )
        print(f"    - Foundation vs LLM comparison saved")

    except Exception as e:
        print(f"    - Aggregate charts error: {e}")
        import traceback
        traceback.print_exc()

    # =========================================================================
    # STEP 5: LLM USAGE REPORT
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 5: LLM USAGE STATISTICS")
    print("=" * 70)

    if llm_usage_stats:
        # Convert to DataFrame for analysis and saving
        usage_df = pd.DataFrame(llm_usage_stats.values())

        # Save ALL usage statistics to CSV
        usage_df.to_csv(results_path / 'llm_usage_statistics.csv', index=False)
        print(f"\n  Saved: llm_usage_statistics.csv (all usage data)")

        # =====================================================================
        # PER-UTILITY USAGE FILES
        # =====================================================================
        if 'utility' in usage_df.columns:
            utilities = usage_df['utility'].unique()
            print(f"\n  Saving per-utility LLM usage files...")

            for utility in utilities:
                utility_usage = usage_df[usage_df['utility'] == utility].copy()

                # Save per-utility CSV
                utility_usage.to_csv(results_path / f'{utility}_llm_usage.csv', index=False)

                # Print per-utility summary table
                print(f"\n  {'='*80}")
                print(f"  LLM USAGE - {utility.upper()}")
                print(f"  {'='*80}")
                print(f"  {'Model':<20} {'Strategy':<12} {'Input':>10} {'Output':>10} {'Total':>10} {'Cost ($)':>10} {'Time(s)':>8}")
                print(f"  {'-'*80}")

                for _, row in utility_usage.sort_values('cost_usd', ascending=False).iterrows():
                    model = row.get('model', 'N/A')[:18]
                    strategy = row.get('strategy', 'N/A')[:10]
                    input_tok = row.get('input_tokens', 0)
                    output_tok = row.get('output_tokens', 0)
                    total_tok = row.get('total_tokens', 0)
                    cost = row.get('cost_usd', 0)
                    exec_time = row.get('execution_time_sec', 0)

                    print(f"  {model:<20} {strategy:<12} {input_tok:>10,.0f} {output_tok:>10,.0f} {total_tok:>10,.0f} ${cost:>9.4f} {exec_time:>8.1f}")

                print(f"  {'-'*80}")
                print(f"  {'TOTAL':<20} {'':<12} {utility_usage['input_tokens'].sum():>10,.0f} {utility_usage['output_tokens'].sum():>10,.0f} {utility_usage['total_tokens'].sum():>10,.0f} ${utility_usage['cost_usd'].sum():>9.4f} {utility_usage['execution_time_sec'].sum():>8.1f}")
                print(f"  Saved: {utility}_llm_usage.csv")

        # =====================================================================
        # AGGREGATE BY MODEL (across all utilities)
        # =====================================================================
        if 'model' in usage_df.columns and len(usage_df) > 0:
            model_summary = usage_df.groupby('model').agg({
                'input_tokens': 'sum',
                'output_tokens': 'sum',
                'total_tokens': 'sum',
                'cost_usd': 'sum',
                'call_count': 'sum',
                'execution_time_sec': 'sum'
            }).reset_index()
            model_summary['avg_cost_per_call'] = model_summary['cost_usd'] / model_summary['call_count']
            model_summary['avg_tokens_per_call'] = model_summary['total_tokens'] / model_summary['call_count']

            model_summary.to_csv(results_path / 'llm_usage_by_model.csv', index=False)

            print(f"\n  {'='*90}")
            print(f"  AGGREGATE LLM USAGE BY MODEL (All Utilities)")
            print(f"  {'='*90}")
            print(f"  {'Model':<25} {'Total Tokens':>15} {'Cost ($)':>12} {'Calls':>8} {'Avg $/call':>12}")
            print(f"  {'-'*90}")
            for _, row in model_summary.sort_values('cost_usd', ascending=False).iterrows():
                print(f"  {row['model']:<25} {row['total_tokens']:>15,.0f} ${row['cost_usd']:>11.4f} {row['call_count']:>8.0f} ${row['avg_cost_per_call']:>11.6f}")
            print(f"  {'-'*90}")
            print(f"  {'TOTAL':<25} {model_summary['total_tokens'].sum():>15,.0f} ${model_summary['cost_usd'].sum():>11.4f} {model_summary['call_count'].sum():>8.0f}")
            print(f"  Saved: llm_usage_by_model.csv")

        # =====================================================================
        # AGGREGATE BY PROVIDER
        # =====================================================================
        if 'provider' in usage_df.columns and len(usage_df) > 0:
            provider_summary = usage_df.groupby('provider').agg({
                'input_tokens': 'sum',
                'output_tokens': 'sum',
                'total_tokens': 'sum',
                'cost_usd': 'sum',
                'call_count': 'sum',
                'execution_time_sec': 'sum'
            }).reset_index()

            provider_summary.to_csv(results_path / 'llm_usage_by_provider.csv', index=False)

            print(f"\n  {'='*80}")
            print(f"  AGGREGATE LLM USAGE BY PROVIDER")
            print(f"  {'='*80}")
            print(f"  {'Provider':<15} {'Input Tokens':>15} {'Output Tokens':>15} {'Cost ($)':>12} {'Time (s)':>10}")
            print(f"  {'-'*80}")
            for _, row in provider_summary.sort_values('cost_usd', ascending=False).iterrows():
                print(f"  {row['provider']:<15} {row['input_tokens']:>15,.0f} {row['output_tokens']:>15,.0f} ${row['cost_usd']:>11.4f} {row['execution_time_sec']:>10.1f}")
            print(f"  {'-'*80}")
            print(f"  {'TOTAL':<15} {provider_summary['input_tokens'].sum():>15,.0f} {provider_summary['output_tokens'].sum():>15,.0f} ${provider_summary['cost_usd'].sum():>11.4f} {provider_summary['execution_time_sec'].sum():>10.1f}")
            print(f"  Saved: llm_usage_by_provider.csv")

        # =====================================================================
        # AGGREGATE BY STRATEGY
        # =====================================================================
        if 'strategy' in usage_df.columns and len(usage_df) > 0:
            strategy_summary = usage_df.groupby('strategy').agg({
                'input_tokens': 'sum',
                'output_tokens': 'sum',
                'total_tokens': 'sum',
                'cost_usd': 'sum',
                'call_count': 'sum',
                'execution_time_sec': 'sum'
            }).reset_index()
            strategy_summary['avg_tokens_per_call'] = strategy_summary['total_tokens'] / strategy_summary['call_count']

            strategy_summary.to_csv(results_path / 'llm_usage_by_strategy.csv', index=False)

            print(f"\n  {'='*75}")
            print(f"  AGGREGATE LLM USAGE BY PROMPTING STRATEGY")
            print(f"  {'='*75}")
            print(f"  {'Strategy':<15} {'Total Tokens':>15} {'Cost ($)':>12} {'Calls':>8} {'Avg Tok/Call':>12}")
            print(f"  {'-'*75}")
            for _, row in strategy_summary.sort_values('cost_usd', ascending=False).iterrows():
                print(f"  {row['strategy']:<15} {row['total_tokens']:>15,.0f} ${row['cost_usd']:>11.4f} {row['call_count']:>8.0f} {row['avg_tokens_per_call']:>12,.0f}")
            print(f"  {'-'*75}")
            print(f"  Saved: llm_usage_by_strategy.csv")

    else:
        print("\n  No LLM usage statistics collected (foundation models only?)")

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)

    # =========================================================================
    # COMPREHENSIVE COMPARISON: Foundation vs LLM (SAME METRICS)
    # =========================================================================
    evaluator.print_summary_table(eval_type='walkforward')

    # Show SIMPLE HOLDOUT results
    print("\n" + "=" * 50)
    print("APPROACH 1: SIMPLE HOLDOUT (24 test points)")
    print("=" * 50)
    if not comparison_simple.empty:
        print("\nTop 10 Models (by MAE):")
        # Show model_type in output
        cols_to_show = ['model', 'model_type', 'utility', 'mae', 'mape', 'rmse']
        cols_to_show = [c for c in cols_to_show if c in comparison_simple.columns]
        print(comparison_simple[cols_to_show].head(10).to_string(index=False))

        print("\nBest Model per Utility:")
        for utility, model in evaluator.get_best_model_per_utility(eval_type='simple').items():
            print(f"  {utility}: {model}")

    # Show WALK-FORWARD results
    print("\n" + "=" * 50)
    print("APPROACH 2: WALK-FORWARD VALIDATION (216 test points)")
    print("=" * 50)
    if not comparison_wf.empty:
        print("\nTop 10 Models (by MAE):")
        cols_to_show = ['model', 'model_type', 'utility', 'mae', 'mape', 'rmse']
        cols_to_show = [c for c in cols_to_show if c in comparison_wf.columns]
        print(comparison_wf[cols_to_show].head(10).to_string(index=False))

        print("\nBest Model per Utility:")
        for utility, model in evaluator.get_best_model_per_utility(eval_type='walkforward').items():
            print(f"  {utility}: {model}")

    # Overall rankings
    print("\n" + "=" * 50)
    print("OVERALL RANKINGS (Walk-Forward, by average MAE)")
    print("=" * 50)
    try:
        rankings = evaluator.get_model_rankings('mae')
        print(rankings.head(15).to_string())
    except Exception as e:
        print(f"Could not compute rankings: {e}")

    # =========================================================================
    # BEST MODELS SAVED (For Deployment)
    # =========================================================================
    print("\n" + "=" * 50)
    print("BEST MODELS SAVED FOR DEPLOYMENT")
    print("=" * 50)

    # Best per utility
    print("\nBest Model per Utility (saved to JSON):")
    for utility_name, result in best_model_registry.best_models.items():
        model = result['model_name']
        mae = result['metrics']['mae']
        mape = result['metrics']['mape']
        print(f"  {utility_name}: {model}")
        print(f"      MAE: {mae:.2f} | MAPE: {mape:.2f}%")
        print(f"      Config: {utility_name}_best_model_config.json")
        print(f"      Predictions: {utility_name}_best_predictions.csv")

    # Best overall
    if best_model_registry.best_overall:
        print(f"\nBest Overall Model:")
        best = best_model_registry.best_overall
        print(f"  Model: {best['model_name']}")
        print(f"  Utility: {best['utility_name']}")
        print(f"  MAE: {best['metrics']['mae']:.2f} | MAPE: {best['metrics']['mape']:.2f}%")
        print(f"  Config: best_model_overall_config.json")

    print(f"\n\nResults saved to: {results_path.absolute()}")
    print("\nOutput files:")
    print(f"  EVALUATION RESULTS (Common Metrics: MAE, MAPE, RMSE):")
    print(f"    - comparison_table_simple_holdout.csv  (Basic evaluation - 24 pts)")
    print(f"    - comparison_table_walkforward.csv     (Robust evaluation - 216 pts)")
    print(f"    - comparison_table_dual.csv            (Side-by-side comparison)")
    print(f"    - comparison_comprehensive.csv         (Ranked by type: Foundation/LLM)")
    print(f"    - {{utility}}_results.csv               (Per-utility metrics)")
    print(f"  BEST MODEL CONFIGURATIONS (For Deployment):")
    print(f"    - best_models_summary.json             (Summary of best models)")
    print(f"    - best_model_overall_config.json       (Best model overall)")
    print(f"    - {{utility}}_best_model_config.json    (Best model per utility)")
    print(f"    - {{utility}}_best_predictions.csv      (Predictions from best model)")
    print(f"  LLM USAGE & COSTS (LLM models only):")
    print(f"    - llm_usage_statistics.csv             (All usage data)")
    print(f"    - llm_usage_by_model.csv               (Aggregated by LLM model)")
    print(f"    - llm_usage_by_provider.csv            (Aggregated by provider)")
    print(f"    - llm_usage_by_strategy.csv            (Aggregated by strategy)")
    print(f"    - {{utility}}_llm_usage.csv             (Per-utility LLM costs)")
    print(f"  PER-UTILITY VISUALIZATIONS:")
    print(f"    - {{utility}}_predictions_simple.png    (Simple holdout - top 8 models)")
    print(f"    - {{utility}}_predictions_walkforward.png (Walk-forward - top 8 models)")
    print(f"    - {{utility}}_errors.png                (Error distribution - top 6)")
    print(f"  AGGREGATE VISUALIZATIONS:")
    print(f"    - comparison_top15_mae.png             (Top 15 models bar chart)")
    print(f"    - comparison_heatmap_mae.png           (Top 30 models heatmap)")
    print(f"    - comparison_strategies.png            (8 prompting strategies)")
    print(f"    - comparison_llm_backends.png          (12 LLM backends)")
    print(f"    - comparison_foundation_vs_llm.png     (Foundation vs LLM boxplot)")

    # Build usage DataFrames for return value
    usage_dataframes = {}
    if llm_usage_stats:
        usage_df = pd.DataFrame(llm_usage_stats.values())
        usage_dataframes['all'] = usage_df
        if 'model' in usage_df.columns:
            usage_dataframes['by_model'] = usage_df.groupby('model').sum(numeric_only=True).reset_index()
        if 'provider' in usage_df.columns:
            usage_dataframes['by_provider'] = usage_df.groupby('provider').sum(numeric_only=True).reset_index()
        if 'strategy' in usage_df.columns:
            usage_dataframes['by_strategy'] = usage_df.groupby('strategy').sum(numeric_only=True).reset_index()

    return {
        'results': all_results,
        'comparison_simple': comparison_simple,
        'comparison_walkforward': comparison_wf,
        'evaluator': evaluator,
        'llm_usage_stats': llm_usage_stats,      # Raw usage data (dict)
        'llm_usage_dataframes': usage_dataframes  # Aggregated DataFrames
    }


def main():
    parser = argparse.ArgumentParser(
        description='LLM-Based Load Forecasting',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                           # Default comparison (all strategies)
  python main.py --models llmtime-gpt-5 llmtime-claude-sonnet  # Compare LLMs
  python main.py --models cot-gpt-5 cot-claude-opus        # Compare CoT across LLMs
  python main.py --models all                               # Run ALL models
  python main.py --list-models                              # Show all models

Environment Variables:
  OPENAI_API_KEY    - For GPT models
  ANTHROPIC_API_KEY - For Claude models
  GOOGLE_API_KEY    - For Gemini models
  GROQ_API_KEY      - For LLaMA models (via Groq)
  NIXTLA_API_KEY    - For TimeGPT
        """
    )

    parser.add_argument('--data-dir', '-d', default='data')
    parser.add_argument('--results-dir', '-r', default='results')
    parser.add_argument('--models', '-m', nargs='+', default=None)
    parser.add_argument('--utilities', '-u', nargs='+', default=None)
    parser.add_argument('--horizon', '-H', type=int, default=24)
    parser.add_argument('--context-length', '-c', type=int, default=168)
    parser.add_argument('--list-models', action='store_true')

    args = parser.parse_args()

    if args.list_models:
        print("""
================================================================================
AVAILABLE MODELS
================================================================================

FOUNDATION MODELS (No API required)
-------------------------------------------------------------------------------
  chronos, chronos-tiny, chronos-base    Amazon Chronos
  moirai                                  Salesforce Moirai
  timesfm, timesfm-2.0                    Google TimesFM (200M params)
  lag-llama                               Lag-LLaMA (probabilistic)
  ttm, ttm-r2                             IBM Tiny Time Mixers (1M params, fast)
  ttm-finetuned                           TTM with few-shot fine-tuning
  time-llm, time-llm-bert                 Time-LLM (reprogrammed frozen LLM)
  time-llm-light                          Time-LLM without full LLM backbone

API FOUNDATION MODEL
-------------------------------------------------------------------------------
  timegpt                                 Nixtla TimeGPT (NIXTLA_API_KEY)

LLM-BASED FORECASTERS (Strategy-LLM combinations)
-------------------------------------------------------------------------------
Format: {strategy}-{llm}

Strategies:
  llmtime      - Text encoding (original LLMTime approach)
  promptcast   - QA-style prompting
  cot          - Chain-of-Thought reasoning
  fewshot      - Few-shot with examples
  nl           - Natural language paraphrasing
  expert       - Domain expert persona
  patchinstruct - Patch-based (token efficient)
  extknowledge - External knowledge enhanced

LLM Backends (Latest 2025 Models):
  gpt-5.2, o4-mini  (OPENAI_API_KEY)
  claude-opus, claude-sonnet, claude-haiku  (ANTHROPIC_API_KEY) - Claude 4.5
  gemini-2.5-flash, gemini-2.5-pro  (GOOGLE_API_KEY) - Gemini 2.5
  llama-4-maverick, llama-4-scout  (GROQ_API_KEY) - Open Source

Examples:
  llmtime-gpt-5.2          LLMTime with GPT-5.2 (latest flagship)
  llmtime-claude-sonnet    LLMTime with Claude Sonnet 4.5
  llmtime-gemini-flash     LLMTime with Gemini 2.5 Flash
  cot-o4-mini              Chain-of-Thought with O4-mini (reasoning)
  fewshot-claude-opus      Few-shot with Claude Opus 4.5

STATISTICAL BASELINES
-------------------------------------------------------------------------------
  sarima, sarima-auto      SARIMA
  prophet                  Facebook Prophet
  naive-seasonal, naive-mean  Naive baselines

================================================================================
        """)
        return

    run_forecasting_pipeline(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        models=args.models,
        utilities=args.utilities,
        horizon=args.horizon,
        context_length=args.context_length
    )


if __name__ == "__main__":
    main()
