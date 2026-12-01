# VisBench AI

**Automated Visual Intelligence Benchmarking and Evaluation Platform**

> Innodata AI Hackathon 2026 — Challenge 02: Visual Task Factory

VisBench AI is a repeatable evaluation framework that creates controlled visual tasks, preserves independent ground truth, tests multimodal AI models, and reports measurable performance.

---

## 🚀 Features

- **Synthetic Visual Generation** — Bar charts, pie charts, line charts, geometric shapes, and visual patterns with configurable difficulty
- **Automatic Question Generation** — Templates covering identification, counting, comparison, numerical reasoning, trend analysis, and pattern recognition
- **Independent Ground Truth** — Answers calculated from source data, never from AI
- **Multi-Model Evaluation** — Provider-independent adapter interface supporting Google Gemini and OpenAI GPT-4V
- **Reproducible Experiments** — Deterministic seeds and generator versioning
- **Professional Dashboard** — 8-page Streamlit interface with real-time analytics
- **Benchmark Reports** — CSV, JSON, and PDF exports with full metadata

## 📸 Supported Visual Categories

| Category | Difficulty Levels | Question Types |
|---|---|---|
| Bar Charts | Easy / Medium / Hard | Identification, Comparison, Counting, Numerical |
| Pie Charts | Easy / Medium / Hard | Identification, Comparison, Counting, Numerical |
| Line Charts | Easy / Medium / Hard | Identification, Trend, Comparison, Numerical |
| Geometric Shapes | Easy / Medium / Hard | Counting, Identification, Comparison |
| Visual Patterns | Easy / Medium / Hard | Identification, Counting |

## 🏗️ Architecture

```
User Dashboard (Streamlit)
        │
        ▼
┌───────────────────────────────────────────────────┐
│  Visual Generator  →  Question Generator          │
│       │                     │                     │
│       ▼                     ▼                     │
│  Image + Source Data   Question + Answer Type      │
│       │                     │                     │
│       ▼                     ▼                     │
│  Ground Truth Engine (independent calculation)     │
│       │                                           │
│       ▼                                           │
│  Task Storage (SQLite) ◄── Answer Key (private)   │
│       │                                           │
│       ▼                                           │
│  AI Adapter (image + question only, no answer)     │
│       │                                           │
│       ▼                                           │
│  Evaluation Engine → Scoring → Metrics            │
│       │                                           │
│       ▼                                           │
│  Analytics & Reports                              │
└───────────────────────────────────────────────────┘
```

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/your-username/VisBench-AI.git
cd VisBench-AI

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Configure environment
copy .env.example .env
# Edit .env with your API keys (optional — mock mode works without keys)
```

### Requirements

- Python 3.11+ (developed on Python 3.14)
- Dependencies: streamlit, matplotlib, numpy, pandas, pillow, plotly, pytest, python-dotenv, requests

## 🎮 Usage

### Run the Dashboard

```bash
streamlit run app.py
```

### Quick Start

1. **Generate Challenges** — Go to ⚡ Challenge Generator, select category/difficulty, click Generate
2. **Run Evaluation** — Go to 🤖 AI Evaluation, select provider (mock for testing), click Start
3. **View Results** — Go to 📈 Performance Analytics to see accuracy breakdowns
4. **Export Reports** — Go to 📋 Benchmark Reports to download CSV/JSON/PDF

### Configure AI Provider

Edit `.env`:

```
# For Google Gemini
AI_PROVIDER=google
AI_API_KEY=your-gemini-api-key
AI_MODEL=gemini-2.0-flash

# For OpenAI GPT-4V
AI_PROVIDER=openai
AI_API_KEY=your-openai-api-key
AI_MODEL=gpt-4o
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test module
pytest tests/test_generator.py -v
pytest tests/test_evaluator.py -v
pytest tests/test_reproducibility.py -v
pytest tests/test_integration.py -v
```

**129 tests** covering generators, questions, ground truth, evaluators, database, AI adapters, reproducibility, and end-to-end integration.

## 📊 Evaluation Methodology

### Accuracy Calculation

```
accuracy = correct_answers / (correct + incorrect) × 100
```

API failures, timeouts, and invalid responses are reported **separately** and never counted as visual reasoning errors.

### Result Statuses

| Status | Meaning | In Accuracy Denominator? |
|---|---|---|
| `completed_correct` | Answer matches ground truth | ✅ Yes |
| `completed_incorrect` | Answer does not match | ✅ Yes |
| `invalid_response` | Empty or unparseable | ❌ No (reported separately) |
| `api_error` | API failure | ❌ No (reported separately) |
| `timeout` | Request timeout | ❌ No (reported separately) |

### Key Principles

- Ground truth is **independently calculated** from source data, never from AI
- Mock results are **always clearly labeled** and never presented as real performance
- Private answer keys are **never exposed** to the AI model
- Experiments are **reproducible** via random seeds and generator versions

## 📁 Project Structure

```
VisBench-AI/
├── app.py                    # Streamlit entry point
├── config.py                 # Central configuration
├── requirements.txt
├── .env.example
├── generator/                # Visual task generators
│   ├── chart_generator.py    # Bar, pie, line charts
│   ├── shape_generator.py    # Geometric shapes
│   ├── pattern_generator.py  # Visual patterns
│   ├── image_manager.py      # Image I/O and validation
│   └── seed_manager.py       # Deterministic seed control
├── questions/                # Question generation
│   ├── question_generator.py
│   ├── question_templates.py
│   └── difficulty_manager.py
├── ground_truth/             # Independent answer calculation
│   ├── answer_calculator.py
│   ├── validator.py
│   └── answer_repository.py
├── ai_engine/                # AI model integration
│   ├── base_adapter.py       # Abstract adapter interface
│   ├── mock_adapter.py       # Testing adapter (clearly labeled)
│   ├── api_adapter.py        # Gemini / OpenAI adapter
│   ├── prompt_manager.py     # Prompt templates and versioning
│   └── response_processor.py # JSON extraction from LLM output
├── evaluator/                # Scoring and metrics
│   ├── answer_checker.py     # Text and numeric matching
│   ├── answer_normalizer.py  # Answer normalization
│   ├── scoring.py            # Score calculation
│   ├── metrics.py            # Accuracy, latency, failure rates
│   └── error_classifier.py   # Error categorization
├── database/                 # SQLite persistence
│   ├── db.py                 # Connection management
│   ├── models.py             # Dataclass models
│   └── repositories.py       # Data access layer
├── analytics/                # Performance analysis
│   ├── performance.py        # Run summaries and aggregation
│   ├── comparison.py         # Cross-model comparison
│   └── visualizations.py     # Plotly chart builder
├── reports/                  # Report generation
│   └── report_generator.py   # CSV, JSON, PDF exports
├── pages/                    # Streamlit dashboard pages
│   ├── overview.py
│   ├── challenge_generator.py
│   ├── dataset_explorer.py
│   ├── ai_evaluation.py
│   ├── model_comparison.py
│   ├── performance_analytics.py
│   ├── benchmark_reports.py
│   └── settings.py
├── docs/                     # API, testing, and demo guides
├── tests/                    # Pytest suite (129 tests)
├── generated/                # Generated images (gitignored)
└── datasets/                 # Task and result data (gitignored)
```

## 🔒 Security

- API keys stored only in environment variables (`.env` is gitignored)
- Private answer keys separated from model-facing payloads
- Generator version, seed, and prompt version recorded for auditability
- API timeouts and bounded retries prevent hanging

## 👥 Team

Built for Innodata AI Hackathon 2026 — Challenge 02: Visual Task Factory.

## 📄 License

This project was developed for hackathon evaluation purposes.
