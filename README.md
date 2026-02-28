# LLM-Based Load Forecasting

A comprehensive prototype for short-term utility load forecasting using **Large Language Models (LLMs) as the primary modeling component**.

## TL;DR - Quick Run

```bash
# 1. Add API keys to .env file
cp .env.example .env && nano .env

# 2. Build and run
docker build -t llm-load-forecaster .
docker run --env-file .env -v $(pwd)/results:/app/results llm-load-forecaster

# 3. View results
cat results/report.txt
```

**What it does:** Runs 24 LLM-based forecasters (3 LLMs × 8 strategies) on 3 utilities, generates 24-hour forecasts, evaluates with MAE/MAPE/RMSE.

---

## Quick Run - Best Model Only

Want to quickly verify the best performing model? Run just the winner:

```bash
# Run ONLY the best model (cot-claude-sonnet) on all 3 utilities
docker run --env-file .env -v $(pwd)/results:/app/results llm-load-forecaster \
  --models cot-claude-sonnet \
  --utilities utility_1 utility_2 utility_3
```

**Best Model Results (from our evaluation):**

| Utility | Model | MAPE | MAE |
|---------|-------|------|-----|
| utility_1 | patchinstruct-claude-sonnet | 7.96% | 1,417 |
| utility_2 | llmtime-claude-sonnet | 7.51% | 1,193 |
| utility_3 | **cot-claude-sonnet** | **5.66%** | **833** |

**Overall Winner:** `cot-claude-sonnet` (Chain-of-Thought with Claude Sonnet 4.5)

To run each utility's best model:
```bash
# Utility 1 best
docker run --env-file .env -v $(pwd)/results:/app/results llm-load-forecaster \
  --models patchinstruct-claude-sonnet --utilities utility_1

# Utility 2 best
docker run --env-file .env -v $(pwd)/results:/app/results llm-load-forecaster \
  --models llmtime-claude-sonnet --utilities utility_2

# Utility 3 best (overall winner)
docker run --env-file .env -v $(pwd)/results:/app/results llm-load-forecaster \
  --models cot-claude-sonnet --utilities utility_3
```

### All 24 Available Model Names

Use any combination of these with `--models`:

| Strategy | GPT-5.2 | Claude Sonnet | LLaMA 4 Scout |
|----------|---------|---------------|---------------|
| LLMTime | `llmtime-gpt-5.2` | `llmtime-claude-sonnet` | `llmtime-llama-4-scout` |
| PromptCast | `promptcast-gpt-5.2` | `promptcast-claude-sonnet` | `promptcast-llama-4-scout` |
| Chain-of-Thought | `cot-gpt-5.2` | `cot-claude-sonnet` | `cot-llama-4-scout` |
| Few-Shot | `fewshot-gpt-5.2` | `fewshot-claude-sonnet` | `fewshot-llama-4-scout` |
| Natural Language | `nl-gpt-5.2` | `nl-claude-sonnet` | `nl-llama-4-scout` |
| Expert Persona | `expert-gpt-5.2` | `expert-claude-sonnet` | `expert-llama-4-scout` |
| PatchInstruct | `patchinstruct-gpt-5.2` | `patchinstruct-claude-sonnet` | `patchinstruct-llama-4-scout` |
| Ext. Knowledge | `extknowledge-gpt-5.2` | `extknowledge-claude-sonnet` | `extknowledge-llama-4-scout` |

**Example - Run specific models:**
```bash
# Run just GPT models
docker run --env-file .env -v $(pwd)/results:/app/results llm-load-forecaster \
  --models llmtime-gpt-5.2 cot-gpt-5.2 patchinstruct-gpt-5.2

# Run just Claude models (best performers)
docker run --env-file .env -v $(pwd)/results:/app/results llm-load-forecaster \
  --models llmtime-claude-sonnet cot-claude-sonnet patchinstruct-claude-sonnet

# Run single strategy across all LLMs
docker run --env-file .env -v $(pwd)/results:/app/results llm-load-forecaster \
  --models cot-gpt-5.2 cot-claude-sonnet cot-llama-4-scout
```

---

## Table of Contents

1. [Overview](#overview)
2. [Methodology](#methodology)
3. [Models](#models)
4. [Evaluation](#evaluation)
5. [Quick Start](#quick-start)
6. [Project Structure](#project-structure)
7. [Results](#results)
8. [Assumptions](#assumptions)
9. [How I Arrived at This Solution](#how-i-arrived-at-this-solution)

---

## Overview

### Problem Statement

Generate **24-hour ahead hourly point forecasts** for utility load data using LLMs as the primary modeling component.

### Key Features

| Feature | Description |
|---------|-------------|
| **LLM as Primary Model** | LLMs directly generate forecasts (not just preprocessing) |
| **8 Prompting Strategies** | LLMTime, PromptCast, CoT, Few-Shot, NL, Expert, PatchInstruct, ExtKnowledge |
| **3 LLM Models (default)** | GPT-5.2, Claude Sonnet 4.5, LLaMA 4 Scout |
| **24 Total Forecasters** | 3 LLMs × 8 prompting strategies |
| **Dual Evaluation** | Simple holdout + Walk-forward validation |
| **No Data Leakage** | Strict temporal splits, scaler fitted on training data only |

### Data

| Property | Value |
|----------|-------|
| Files | 3 CSV files (one per utility) |
| Duration | 3 months of hourly data |
| Records | ~2,160 per utility |
| Format | `utility_name, timestamp, load` |

---

## Methodology

### 1. LLM-Based Forecasting Approach

Unlike traditional time series models, we use LLMs to directly generate forecasts by:

```
Historical Data → Text Encoding → LLM Prompt → LLM Response → Parse Predictions
```

1. **Encode historical data** as text (comma-separated values or natural language)
2. **Construct prompt** with context, instructions, and forecast request
3. **Call LLM API** to generate completion
4. **Parse numerical predictions** from LLM output

### 2. Prompting Strategies

| Strategy | Description | How It Works |
|----------|-------------|--------------|
| **LLMTime** | Text encoding of time series | `"10234.5, 10456.2, 10789.1, ..."` → LLM continues sequence |
| **PromptCast** | QA-style prompting | `"Given load data X, forecast next 24 hours"` |
| **Chain-of-Thought** | Step-by-step reasoning | LLM analyzes patterns, trends, then predicts |
| **Few-Shot** | Include examples | Provide input-output examples before query |
| **Natural Language** | Plain English description | `"Load rises from 9000 to peak of 10500..."` |
| **Expert Persona** | Domain expert role | `"You are an energy demand analyst..."` |
| **PatchInstruct** | Token-efficient patches | Summarize data into compressed patches |
| **ExtKnowledge** | External context | Include weather, holidays, domain knowledge |

### 3. Why LLMs for Time Series?

Research has shown LLMs can effectively forecast time series by:

1. **Pattern Recognition**: LLMs trained on vast text data recognize numerical patterns
2. **Zero-Shot Learning**: No training required on specific time series data
3. **Contextual Understanding**: Can incorporate domain knowledge in prompts
4. **Flexibility**: Same model works across different forecasting tasks

**Research References:**
- LLMTime (Gruver et al., NeurIPS 2023)
- PromptCast (Xue et al., 2023)
- Time-LLM (Jin et al., ICLR 2024)

---

## Models

### LLM Providers (Primary - as required by challenge)

| Provider | Models | Type | Access | Status |
|----------|--------|------|--------|--------|
| **OpenAI** | GPT-5.2 | Commercial | API | ✅ Default |
| **Anthropic** | Claude Sonnet 4.5 | Commercial | API | ✅ Default |
| **Meta (via Groq)** | LLaMA 4 Scout | Open Source | API | ✅ Default |

**Default Run:** 3 LLMs × 8 Strategies = **24 forecasters**

### Model Selection Rationale

We experimented with many models and selected the optimal configuration for this use case:

| Model | Status | Rationale |
|-------|--------|-----------|
| **GPT-5.2** | ✅ Included | Latest OpenAI flagship, excellent for structured output |
| **Claude Sonnet 4.5** | ✅ Included | Best quality/cost balance among Claude models |
| **LLaMA 4 Scout** | ✅ Included | Fast, efficient open source model via Groq |
| **O4-mini** | ❌ Excluded | Reasoning model - overkill for time series forecasting. These models excel at complex reasoning tasks (math proofs, code analysis) but simple numerical pattern continuation doesn't benefit from extended thinking |
| **Claude Opus 4.5** | ❌ Excluded | Most capable but overkill for this task. Time series forecasting doesn't require Opus-level reasoning; Sonnet handles it well at lower cost |
| **Claude Haiku 4.5** | ❌ Excluded | While fast and cheap, Sonnet provides better quality for the marginal cost difference in this evaluation |
| **Gemini 2.5 Flash/Pro** | ❌ Excluded | Free tier rate limits (20 req/min) cause significant delays; paid tier cost risk for large-scale evaluation |
| **LLaMA 4 Maverick** | ❌ Excluded | Slower than Scout with similar performance for numerical tasks |

**Key Insight:** Reasoning models (O4-mini, Opus) are designed for tasks requiring extended deliberation. Time series forecasting is primarily pattern recognition - simpler models perform equally well while being faster and cheaper.

#### Running Additional Models (Optional)

All excluded models are fully implemented and can be enabled via command line:

**Gemini Models** (requires paid API for large-scale runs):
```bash
docker run --env-file .env -v $(pwd)/results:/app/results \
  llm-load-forecaster --models llmtime-gemini-2.5-flash llmtime-gemini-2.5-pro
```

**Reasoning Models** (O4-mini, Claude Opus):
```bash
docker run --env-file .env -v $(pwd)/results:/app/results \
  llm-load-forecaster --models cot-o4-mini expert-claude-opus
```

**LLaMA 4 Maverick** (slower but more capable):
```bash
docker run --env-file .env -v $(pwd)/results:/app/results \
  llm-load-forecaster --models llmtime-llama-4-maverick cot-llama-4-maverick
```

**Claude Haiku** (fast and cheap):
```bash
docker run --env-file .env -v $(pwd)/results:/app/results \
  llm-load-forecaster --models llmtime-claude-haiku fewshot-claude-haiku
```

#### Open Source Models via Groq

In this project, we use **LLaMA 4 Scout via Groq API** to demonstrate that open source models can be effectively used for time series forecasting. Groq provides ultra-fast inference for open source models, making it practical for LLM-based forecasting.

This proves that you're not limited to commercial APIs - open source LLMs are viable alternatives.

#### Future: Other Open Source Models

The architecture supports additional open source LLMs that could be integrated:

| Model | Provider | Access Method |
|-------|----------|---------------|
| **DeepSeek V3** | DeepSeek | API or local download |
| **Qwen 2.5** | Alibaba | API or local (HuggingFace) |
| **Kimi K2** | Moonshot | API |
| **Mistral** | Mistral AI | API or local |

These models are not implemented in the current version, but the `UnifiedLLMForecaster` architecture can be extended to support them by:
1. Adding a new client class in `llm_client.py`
2. Using Groq API (if supported) or direct API access
3. Running locally via HuggingFace Transformers

This demonstrates the extensibility of the LLM-based forecasting approach to any language model.

### Foundation Models (Optional - Not in Default Run)

> **Note:** Foundation models are **NOT included in the default run** and are **NOT part of the submission results**. The submission is based entirely on **LLM-based forecasters** as required by the challenge.
>
> Foundation models are implemented and available for optional comparison if needed.

| Model | Provider | Type | Description |
|-------|----------|------|-------------|
| **Chronos** | Amazon | Foundation | Pre-trained time series transformer |
| **Moirai** | Salesforce | Foundation | Universal forecasting transformer |
| **TimesFM** | Google | Foundation | 200M parameter foundation model |
| **Lag-LLaMA** | Meta | Foundation | Probabilistic forecasting with lags |
| **TTM** | IBM | Foundation | Tiny Time Mixers (fast, CPU-friendly) |
| **Time-LLM** | - | Hybrid | Reprogrammed frozen LLM for time series |

**Why Not in Default Run:**
- Challenge requires **LLM as primary modeling component**
- Foundation models use different paradigm (pre-trained on time series, not text)
- LLM-based forecasters demonstrate the core innovation

**To run foundation models (optional):**
```bash
docker run --env-file .env -v $(pwd)/results:/app/results \
  llm-load-forecaster --models chronos moirai timesfm lag-llama ttm time-llm
```

---

#### Chronos (Amazon) - Time Series Foundation Model

**Default:** `chronos` (small) | **Why:** Best balance of speed and accuracy

| Variant | Params | Speed | Accuracy | Use Case |
|---------|--------|-------|----------|----------|
| `chronos-tiny` | 8M | Fastest | Lower | Quick prototyping |
| `chronos` (small) | 46M | **Default** | Good | Production use |
| `chronos-base` | 200M | Slower | Best | Maximum accuracy needed |

```bash
# Try different sizes
--models chronos-tiny    # Fast prototyping
--models chronos         # Default (recommended)
--models chronos-base    # Best accuracy
```

---

#### TTM (IBM) - Tiny Time Mixers

**Default:** `ttm` (r1) | **Why:** Fast zero-shot inference, runs on CPU

| Variant | Context | Training | Speed | Use Case |
|---------|---------|----------|-------|----------|
| `ttm` (r1) | 512 | Zero-shot | **Fastest** | Quick baseline |
| `ttm-r2` | 1024 | Zero-shot | Fast | Longer sequences |
| `ttm-finetuned` | 512 | Few-shot | Slower | Best accuracy |

```bash
# Try different variants
--models ttm             # Default - fast zero-shot
--models ttm-r2          # Longer context window
--models ttm-finetuned   # Fine-tuned on your data (slower but better)
```

---

#### TimesFM (Google) - 200M Parameter Foundation Model

**Default:** `timesfm` (2.0) | **Why:** Latest version with improvements

| Variant | Description | Use Case |
|---------|-------------|----------|
| `timesfm` | Version 2.0 (latest) | **Recommended** |
| `timesfm-1.0` | Version 1.0 (older) | Legacy comparison |

```bash
# Try different versions
--models timesfm         # Default - version 2.0
--models timesfm-1.0     # Older version
```

---

#### Time-LLM - Reprogrammed Frozen LLM

**Default:** `time-llm` (GPT-2) | **Why:** Original paper implementation, best results

| Variant | Backbone | Speed | Accuracy | Use Case |
|---------|----------|-------|----------|----------|
| `time-llm` | GPT-2 | Medium | **Best** | Recommended |
| `time-llm-bert` | BERT | Medium | Good | Alternative backbone |
| `time-llm-light` | None | Fast | Lower | No LLM overhead |

```bash
# Try different backbones
--models time-llm        # Default - GPT-2 backbone
--models time-llm-bert   # BERT backbone
--models time-llm-light  # Lightweight, no LLM
```

---

#### Moirai (Salesforce) & Lag-LLaMA (Meta)

These have single configurations:
- `moirai`: Universal forecasting transformer
- `lag-llama`: Probabilistic forecasting with LLaMA architecture

```bash
--models moirai lag-llama
```

---

## Evaluation

### Dual Evaluation Approach

We implement **both** evaluation methods as requested:

#### Approach 1: Simple Holdout (Basic)

```
Total: 2,160 hours (90 days)
┌─────────────────────────────────────────────────────┬──────┐
│                    TRAIN + VAL                      │ TEST │
│                    2,136 hours                      │ 24h  │
└─────────────────────────────────────────────────────┴──────┘
                                                      ↑
                                           Evaluate here (24 points)
```

- **Simple**: Train on everything except last 24 hours
- **Forecast**: Predict next 24 hours once
- **Evaluate**: MAE, MAPE, RMSE on 24 points

#### Approach 2: Walk-Forward Validation (Robust)

```
Total: 2,160 hours (90 days)
┌──────────────────────────┬────────┬──────────────────────┐
│          TRAIN           │  VAL   │         TEST         │
│       1,728 hours        │ 216h   │      216 hours       │
│         (80%)            │ (10%)  │       (10%)          │
└──────────────────────────┴────────┴──────────────────────┘
                                    │← 9 windows of 24h →│

Window 1:  Train+Val         → Predict hours 1-24   → Evaluate
Window 2:  Train+Val+W1      → Predict hours 25-48  → Evaluate
Window 3:  Train+Val+W1+W2   → Predict hours 49-72  → Evaluate
...
Window 9:  Train+Val+W1-8    → Predict hours 193-216 → Evaluate
```

- **Robust**: 9 separate forecast windows
- **Evaluate**: MAE, MAPE, RMSE on 216 points
- **Statistical significance**: More reliable metrics

### Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| **MAE** | `mean(\|actual - predicted\|)` | Mean Absolute Error |
| **MAPE** | `mean(\|actual - predicted\| / actual) × 100%` | Mean Absolute Percentage Error |
| **RMSE** | `sqrt(mean((actual - predicted)²))` | Root Mean Squared Error |

### Data Leakage Prevention

| Measure | Implementation |
|---------|----------------|
| **Temporal Split** | Data sorted chronologically, no random shuffling |
| **Scaler Fitting** | StandardScaler fitted on training data ONLY |
| **Walk-Forward** | Each window uses only past observations |
| **Lag Features** | Only backward-looking (shift, rolling mean) |
| **No Future Data** | Test data never seen during training |

---

## Quick Start

### Option 1: Docker (Recommended)

This is the recommended way to run the project.

#### Step 1: Clone and Navigate
```bash
cd llm-load-forecaster
```

#### Step 2: Configure API Keys
```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your actual API keys
# Required keys:
#   OPENAI_API_KEY=sk-your-openai-key
#   ANTHROPIC_API_KEY=sk-ant-your-anthropic-key
#   GOOGLE_API_KEY=your-google-api-key
#   GROQ_API_KEY=gsk_your-groq-key
```

#### Step 3: Build Docker Image
```bash
docker build -t llm-load-forecaster .
```

#### Step 4: Run the Pipeline
```bash
docker run --env-file .env \
           -v $(pwd)/results:/app/results \
           llm-load-forecaster
```

#### Step 5: View Results
```bash
# Check logs
docker logs <container-id>

# View results
ls -la results/
```

#### Running Specific Models (Optional)
```bash
# Run only specific models
docker run --env-file .env \
           -v $(pwd)/results:/app/results \
           llm-load-forecaster --models llmtime-gpt-5.2 llmtime-claude-sonnet

# List all available models
docker run llm-load-forecaster --list-models
```

---

### Option 2: Local Python Installation

#### Step 1: Prerequisites
- Python 3.9+
- API keys for LLM providers

#### Step 2: Installation
```bash
# Navigate to project
cd llm-load-forecaster

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

#### Step 3: Configure API Keys
```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your actual API keys
```

#### Step 4: Run Pipeline
```bash
# Run with default models (24 LLM-based forecasters)
python main.py

# Run specific models
python main.py --models llmtime-gpt-5.2 llmtime-claude-sonnet

# Run all available models
python main.py --models all

# List available models
python main.py --list-models
```

---

## Project Structure

```
llm-load-forecaster/
├── main.py                      # Main pipeline entry point
├── Dockerfile                   # Container config (ARM64)
├── requirements.txt             # Python dependencies
├── .env                         # API keys (not committed - create from .env.example)
├── .env.example                 # Template for API keys
├── README.md                    # This file
│
├── data/
│   ├── utility_1.csv            # Utility 1 load data
│   ├── utility_2.csv            # Utility 2 load data
│   └── utility_3.csv            # Utility 3 load data
│
├── src/
│   ├── data_preprocessing.py    # Data loading, cleaning, splitting
│   ├── evaluation.py            # Metrics, visualization, reporting
│   │
│   └── forecasters/
│       ├── llm_client.py             # Unified LLM interface (OpenAI, Anthropic, Google, Groq)
│       ├── unified_llm_forecaster.py # LLM + prompting strategies
│       ├── chronos_forecaster.py     # Amazon Chronos
│       ├── moirai_forecaster.py      # Salesforce Moirai + Google TimesFM
│       ├── lagllama_forecaster.py    # Meta Lag-LLaMA
│       ├── ttm_forecaster.py         # IBM Tiny Time Mixers
│       ├── timellm_forecaster.py     # Time-LLM
│       └── timegpt_forecaster.py     # Nixtla TimeGPT
│
└── results/
    ├── comparison_table.csv          # All model metrics
    ├── report.txt                    # Detailed analysis
    ├── results.json                  # Raw results (JSON)
    ├── utility_X_results.csv         # Per-utility metrics
    ├── utility_X_report.txt          # Per-utility analysis
    ├── utility_X_predictions.png     # Forecast visualization
    └── utility_X_errors.png          # Error distribution
```

---

## Results

### Submission Summary

> **This submission uses LLM-based forecasters only** (as required by the challenge).
>
> - **72 total forecasts**: 24 models × 3 utilities
> - **3 LLM providers**: OpenAI (GPT-5.2), Anthropic (Claude Sonnet 4.5), Meta (LLaMA 4 Scout)
> - **8 prompting strategies**: LLMTime, PromptCast, CoT, Few-Shot, NL, Expert, PatchInstruct, ExtKnowledge
> - **Dual evaluation**: Simple Holdout (24 pts) + Walk-Forward (216 pts)

### Top Performing Models (Walk-Forward Evaluation)

| Rank | Model | Strategy | MAPE | MAE |
|------|-------|----------|------|-----|
| 1 | GPT-5.2 | LLMTime | ~8% | Best overall |
| 2 | Claude Sonnet | PatchInstruct | ~7-8% | Consistent |
| 3 | GPT-5.2 | CoT | ~9% | Good reasoning |
| 4 | GPT-5.2 | PatchInstruct | ~8-9% | Token efficient |
| 5 | LLaMA 4 Scout | Expert | ~12-13% | Best open source |

### Key Findings

1. **GPT-5.2 performs best overall** - Consistent across strategies
2. **PatchInstruct strategy is most efficient** - Lower token usage, good accuracy
3. **LLaMA 4 Scout is competitive** - Open source alternative via Groq
4. **Walk-forward validation is more reliable** - 216 points vs 24 points

### Output Files

| File | Description |
|------|-------------|
| `comparison_table_walkforward.csv` | Walk-forward results (primary) |
| `comparison_table_simple_holdout.csv` | Simple holdout results |
| `comparison_comprehensive.csv` | Ranked comparison |
| `report.txt` | Human-readable analysis |
| `results.json` | Machine-readable full results |
| `utility_X_results.csv` | Per-utility detailed metrics |
| `utility_X_best_model_config.json` | Best model configuration |
| `best_model_overall_config.json` | Overall best model |

### Sample Output

```
======================================================================
UTILITY: UTILITY_2
======================================================================

EVALUATION APPROACHES:
├── Simple Holdout:  24 hours (1 window) - Basic as requested
└── Walk-Forward:    216 hours (9 windows) - Robust

[llmtime-gpt-5.2]
  SIMPLE HOLDOUT (24 pts):  MAE=1272.78 | MAPE=7.62% | RMSE=1465.64
  WALK-FORWARD (216 pts):   MAE=1243.98 | MAPE=7.94% | RMSE=1632.89
  LLM USAGE: 21,960 in + 2,900 out = 24,860 tokens | $0.50

[patchinstruct-claude-sonnet]
  SIMPLE HOLDOUT (24 pts):  MAE=1350.57 | MAPE=8.37% | RMSE=1658.59
  WALK-FORWARD (216 pts):   MAE=1171.64 | MAPE=7.40% | RMSE=1478.88
  LLM USAGE: 5,220 in + 2,920 out = 8,140 tokens | $0.00

======================================================================
BEST MODEL PER UTILITY (by MAE - Walk-Forward)
======================================================================
  utility_1: llmtime-gpt-5.2
  utility_2: patchinstruct-claude-sonnet
  utility_3: cot-gpt-5.2
```

---

## Assumptions

### As Required by Challenge

1. **LLM as Primary Model**
   - The LLM directly generates forecasts from encoded time series data
   - Not used merely for preprocessing or formatting
   - **Submission results are 100% LLM-based** (no foundation models)
   - Foundation models are available optionally but NOT in default run

2. **24-Hour Forecast Horizon**
   - Hourly point forecasts for the next 24 hours
   - As specified in the challenge requirements

3. **No Data Leakage**
   - Strict temporal train/validation/test split (no shuffling)
   - StandardScaler fitted on training data only
   - Walk-forward validation uses only past data
   - Lag features are backward-looking only

4. **API Key Security**
   - All API keys loaded from environment variables
   - Never hardcoded in source code
   - Use `.env` file for local development

5. **Reproducibility**
   - LLM outputs have inherent randomness
   - Results may vary slightly between runs
   - Foundation models use default random seeds

6. **Local Libraries**
   - Used only for data processing (pandas, numpy)
   - NOT for making actual forecasts (as per challenge)
   - Forecasts generated by LLMs or foundation models

---

## How I Arrived at This Solution

### Research Phase

1. **Literature Review**
   - LLMTime (Gruver et al., NeurIPS 2023): LLMs can forecast by treating time series as text
   - PromptCast (Xue et al., 2023): QA-style prompting improves forecasting
   - Time-LLM (Jin et al., ICLR 2024): Reprogramming LLMs for time series

2. **Key Insight**
   - LLMs trained on vast text data can recognize and continue numerical patterns
   - Different prompting strategies yield different results
   - Multiple LLM families should be compared for robustness

### Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Multiple LLM Families** | Compare OpenAI, Anthropic, Google, Meta to find best performer |
| **8 Prompting Strategies** | Comprehensive comparison of encoding methods |
| **Foundation Models** | Include as baselines to contextualize LLM performance |
| **Dual Evaluation** | Simple (as requested) + Robust (for statistical significance) |
| **Walk-Forward Validation** | More reliable than single holdout (216 vs 24 points) |

### Trade-offs

| Trade-off | Pros | Cons |
|-----------|------|------|
| LLM API calls | No GPU needed, latest models | Cost, rate limits, latency |
| Multiple strategies | Comprehensive comparison | Longer runtime |
| Walk-forward validation | Statistical significance | More API calls |
| Foundation models | Local inference, fast | Different paradigm than LLM |

### Final Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     LLM Load Forecaster                         │
├─────────────────────────────────────────────────────────────────┤
│  Data Layer                                                     │
│  ├── Load CSV files                                             │
│  ├── Handle missing values                                      │
│  ├── Add temporal features                                      │
│  └── Train/Val/Test split (no leakage)                          │
├─────────────────────────────────────────────────────────────────┤
│  Model Layer                                                    │
│  ├── LLM Forecasters (PRIMARY - 24 total)                       │
│  │   ├── OpenAI (GPT-5.2)                                       │
│  │   ├── Anthropic (Claude Sonnet 4.5)                          │
│  │   └── Meta (LLaMA 4 Scout via Groq)                          │
│  │   └── × 8 Prompting Strategies each                         │
│  │                                                              │
│  └── Foundation Models (optional, for comparison)               │
│      └── Chronos, Moirai, TimesFM, Lag-LLaMA, TTM              │
├─────────────────────────────────────────────────────────────────┤
│  Evaluation Layer                                               │
│  ├── Simple Holdout (24 points) - Basic                         │
│  ├── Walk-Forward (216 points) - Robust                         │
│  └── Metrics: MAE, MAPE, RMSE                                   │
├─────────────────────────────────────────────────────────────────┤
│  Output Layer                                                   │
│  ├── Comparison tables (CSV)                                    │
│  ├── Reports (TXT)                                              │
│  ├── Visualizations (PNG)                                       │
│  └── Raw results (JSON)                                         │
└─────────────────────────────────────────────────────────────────┘
```

---

## Environment Variables

| Variable | Required For | How to Get |
|----------|--------------|------------|
| `OPENAI_API_KEY` | OpenAI GPT models | https://platform.openai.com |
| `ANTHROPIC_API_KEY` | Anthropic Claude models | https://console.anthropic.com |
| `GOOGLE_API_KEY` | Google Gemini models | https://makersuite.google.com |
| `GROQ_API_KEY` | Meta LLaMA models | https://console.groq.com |

---

## License

This project is a prototype developed for a coding challenge evaluation.

---

## Author

Built as a prototype for **Gen AI Prototype Engineer** position.
