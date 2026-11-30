# VisBench AI — Demo Guide

## Quick Start

### 1. Set Up the Environment

```bash
# Navigate to the project directory
cd "C:\Joyal Joshua\VisBench-AI"

# Activate the virtual environment
.\venv\Scripts\Activate.ps1

# Install dependencies (if not already done)
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Launch the Application

```bash
.\venv\Scripts\streamlit.exe run app.py
```

The dashboard will open at `http://localhost:8501`.

---

## Demo Walkthrough

### Step 1: Overview Dashboard (🏠)

The landing page shows key platform metrics:

- **Total Challenges** — Number of generated visual tasks
- **Completed Evaluations** — Tasks that have been evaluated by AI
- **Overall Accuracy** — Aggregate accuracy across all runs
- **Recent Runs** — Table of recent evaluation runs

> On first launch, all metrics will be zero. This is correct — no data exists yet.

---

### Step 2: Generate Challenges (⚡)

Navigate to **Challenge Generator** in the sidebar.

1. **Select visual types**: Choose from Bar Chart, Pie Chart, Line Chart, Geometric Shapes, Visual Patterns
2. **Select difficulty levels**: Easy, Medium, Hard
3. **Set number of seeds**: How many unique tasks to generate per combination
4. **Click "Generate Challenges"**

The system will:
- Generate synthetic images with known data
- Create answerable questions from the visual data
- Calculate ground truth answers independently
- Validate task consistency
- Store everything in the database

> **Key Point**: Every answer is calculated from the source data, never from an AI model.

---

### Step 3: Explore the Dataset (📂)

Navigate to **Dataset Explorer**.

- Browse all generated tasks
- View images, questions, and metadata
- Filter by category and difficulty
- Verify that images and questions are consistent

---

### Step 4: Run AI Evaluation (🤖)

Navigate to **AI Evaluation Center**.

1. **Select tasks** to evaluate (or use all)
2. **Choose AI adapter**:
   - **Mock Adapter** — Simulates AI responses for pipeline testing (default)
   - **Google Gemini** — Requires `AI_API_KEY` in `.env`
   - **OpenAI GPT-4V** — Requires `AI_API_KEY` in `.env`
3. **Click "Start Evaluation"**

The system will:
- Send images + questions to the AI model
- Collect responses
- Normalize and compare against ground truth
- Classify errors
- Store results

> ⚠️ **Mock results** are clearly labeled and must NEVER be presented as real AI performance.

---

### Step 5: Compare Models (📊)

Navigate to **Model Comparison**.

- Select multiple evaluation runs to compare
- View accuracy, latency, and error rates side by side
- Category and difficulty breakdowns
- Head-to-head analysis (when comparing exactly 2 runs)

---

### Step 6: Analyze Performance (📈)

Navigate to **Performance Analytics**.

- Accuracy gauge charts
- Category breakdown bar charts
- Difficulty breakdown charts
- Error distribution pie charts
- Latency histograms
- Accuracy trend over runs

All charts are interactive (Plotly) — hover, zoom, and pan.

---

### Step 7: Generate Reports (📋)

Navigate to **Benchmark Reports**.

1. Select a completed evaluation run
2. Choose export format:
   - **CSV** — Raw data for spreadsheet analysis
   - **JSON** — Structured data with full metadata
   - **PDF** — Multi-page report with charts
3. Click the export button to download

---

### Step 8: Settings (⚙️)

Navigate to **Settings** to view:

- Current AI provider configuration
- Database statistics
- Application version
- Environment information

---

## Configuration

### Environment Variables (`.env`)

```env
# AI Provider: mock, google, or openai
AI_PROVIDER=mock

# API Key (required for real AI providers)
AI_API_KEY=your-api-key-here

# Model name (optional, provider-specific)
AI_MODEL=gemini-2.0-flash

# Evaluation settings
NUMERIC_TOLERANCE=0.01
AI_TIMEOUT_SECONDS=30
AI_MAX_RETRIES=2
```

### Using a Real AI Provider

1. Open `.env`
2. Set `AI_PROVIDER=google` (or `openai`)
3. Set `AI_API_KEY=your-actual-api-key`
4. Optionally set `AI_MODEL=gemini-2.0-flash`
5. Restart the Streamlit app

---

## Running Tests (for Demo)

```bash
# Run all tests (should show 129 passed)
.\venv\Scripts\python.exe -m pytest tests/ -v --tb=short

# Run only integration tests
.\venv\Scripts\python.exe -m pytest tests/test_integration.py -v
```

---

## Key Demo Points

1. **Fully automated pipeline** — From image generation to scored evaluation
2. **Reproducible** — Same seed always produces identical results
3. **Independent ground truth** — Answers calculated from data, never from AI
4. **Multiple visual types** — Charts, shapes, and patterns
5. **Difficulty scaling** — Easy, medium, hard with appropriate parameters
6. **Professional analytics** — Interactive Plotly charts, not static images
7. **Export-ready** — CSV, JSON, and PDF reports
8. **Provider-agnostic** — Works with mock, Google Gemini, or OpenAI GPT-4V
9. **API failures handled properly** — Not counted as visual reasoning errors
10. **129 automated tests** — Comprehensive coverage with all tests passing
