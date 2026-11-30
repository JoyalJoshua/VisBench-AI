# VisBench AI — Testing Guide

## Overview

VisBench AI uses **pytest** for all automated testing. The test suite covers unit tests,
integration tests, reproducibility tests, and variation tests.

---

## Running Tests

### Run all tests

```bash
.\venv\Scripts\python.exe -m pytest tests/ -v --tb=short
```

### Run specific test modules

```bash
# Unit tests by module
.\venv\Scripts\python.exe -m pytest tests/test_generator.py -v
.\venv\Scripts\python.exe -m pytest tests/test_questions.py -v
.\venv\Scripts\python.exe -m pytest tests/test_ground_truth.py -v
.\venv\Scripts\python.exe -m pytest tests/test_evaluator.py -v
.\venv\Scripts\python.exe -m pytest tests/test_ai_adapter.py -v
.\venv\Scripts\python.exe -m pytest tests/test_database.py -v

# Reproducibility and variation
.\venv\Scripts\python.exe -m pytest tests/test_reproducibility.py -v

# End-to-end integration
.\venv\Scripts\python.exe -m pytest tests/test_integration.py -v
```

### Run with coverage

```bash
.\venv\Scripts\python.exe -m pytest tests/ --cov=. --cov-report=html
```

---

## Test Structure

```
tests/
├── __init__.py
├── test_generator.py         # Visual generator tests (bar, pie, line, shapes, patterns)
├── test_questions.py         # Question generation tests
├── test_ground_truth.py      # Ground truth calculation and validation
├── test_evaluator.py         # Answer checker, scorer, metrics, error classifier
├── test_ai_adapter.py        # Mock adapter, prompt manager, response processor
├── test_database.py          # Database init, repositories, constraints
├── test_reproducibility.py   # Seed reproducibility and meaningful variation
└── test_integration.py       # End-to-end pipeline integration tests
```

---

## Test Categories

### 1. Generator Tests (`test_generator.py`)

| Test | What it verifies |
|------|-----------------|
| Bar chart generation | Image created, source data valid, difficulty params |
| Pie chart generation | Image created, values sum to 100% |
| Line chart generation | Image created, series count matches difficulty |
| Shape generation | Image created, shape count by difficulty |
| Pattern generation | Image created, has missing element |
| Seed reproducibility | Same seed → identical output |
| Different seeds differ | Different seeds → different output |
| SeedManager | Seed generation, deterministic RNG |
| ImageManager | Image validation (valid and missing) |

### 2. Question Tests (`test_questions.py`)

| Test | What it verifies |
|------|-----------------|
| Bar/pie/line chart questions | Valid question text and expected answer |
| Multiple questions | Generate distinct questions for same task |
| Unsupported category | Raises ValueError |
| Difficulty validation | Valid/invalid difficulty levels |
| Question types by difficulty | Easy has fewer types than hard |
| Templates existence | Templates exist for each category |

### 3. Ground Truth Tests (`test_ground_truth.py`)

| Test | What it verifies |
|------|-----------------|
| Bar chart answer | Independently calculated from source data |
| Pie chart answer | Percentage values verified |
| Shape answer | Shape counts verified |
| Pattern answer | Missing value identified |
| Answer matches expected | Calculator output matches question generator |
| Task validation | Valid task passes, missing image/question fails |
| Consistency check | Complete tasks pass consistency |

### 4. Evaluator Tests (`test_evaluator.py`)

| Test | What it verifies |
|------|-----------------|
| Text normalization | Whitespace, case, punctuation handled |
| Numeric normalization | Numbers extracted correctly |
| Correct/wrong text answers | Exact matching works |
| Case insensitivity | "apple" == "Apple" |
| Empty/None handling | Returns invalid_response |
| Numeric matching | Within/outside tolerance |
| Scoring | Correct=1.0, incorrect=0.0, invalid=None |
| Batch scoring | Aggregate statistics correct |
| Error classification | Errors classified by question type |
| Accuracy calculation | Correct denominator (excludes errors) |
| Failure rates | API error/timeout/invalid rates |
| Latency statistics | Mean, median, p95, min, max |

### 5. AI Adapter Tests (`test_ai_adapter.py`)

| Test | What it verifies |
|------|-----------------|
| Mock returns success | Valid response structure |
| Mock model info | Provider, name, is_mock flag |
| Deterministic with seed | Same seed → same result |
| Simulates errors | Error rate produces api_error status |
| Simulates timeouts | Timeout rate produces timeout status |
| Prompt manager | System prompt, evaluation prompt, formatting |
| Response processor | JSON parsing, code block extraction, validation |

### 6. Database Tests (`test_database.py`)

| Test | What it verifies |
|------|-----------------|
| Table creation | All 4 tables exist |
| Foreign keys enabled | PRAGMA foreign_keys = ON |
| Task CRUD | Save, get, count, filter |
| Answer key CRUD | Save and retrieve with JSON metadata |
| Run CRUD | Create, update, get |
| Result CRUD | Save and retrieve |
| Accuracy by run | Correct calculation from results |
| Unique constraint | (run_id, task_id) enforced |

### 7. Reproducibility Tests (`test_reproducibility.py`)

| Test | What it verifies |
|------|-----------------|
| Bar chart reproducible | Same seed → identical categories, values, image |
| Pie chart reproducible | Same seed → identical labels, values |
| Question reproducible | Same seed → identical question text |
| Ground truth reproducible | Same seed → identical answer |
| Bar chart varies | Different seeds → different data |
| Pie chart varies | Different seeds → different segments |
| Shape varies | Different seeds → different shapes |

### 8. Integration Tests (`test_integration.py`)

| Test | What it verifies |
|------|-----------------|
| Full pipeline per category | Generate → question → GT → DB → evaluate → score |
| Multi-task benchmark run | 10 tasks across all categories, full lifecycle |
| Analytics from stored data | PerformanceAnalyzer, ModelComparison |
| Report exports | CSV, JSON, PDF generated correctly |
| API failures not counted | Errors/timeouts excluded from accuracy |
| Ground truth integrity | Always verified from source data |
| Private answer key separate | Ground truth not in task record |
| Database constraints | Foreign keys, unique constraints |
| Mock labeling | Mock results always clearly labeled |

---

## Key Testing Principles

1. **Never fabricate test results** — Tests verify actual behavior, not expected behavior.
2. **Fix the code, not the test** — When a test fails, fix the underlying problem.
3. **API failures ≠ wrong answers** — Timeouts and API errors are never counted as incorrect.
4. **Ground truth is deterministic** — Same seed always produces the same answer.
5. **Mock results are labeled** — Every mock response contains `[MOCK]` identifier.
6. **Tests actually execute** — Don't claim tests pass without running them.

---

## Expected Results

```
tests/test_generator.py         — 21 tests
tests/test_questions.py         — 11 tests
tests/test_ground_truth.py      —  9 tests
tests/test_evaluator.py         — 20 tests
tests/test_ai_adapter.py        — 15 tests
tests/test_database.py          — 12 tests
tests/test_reproducibility.py   —  7 tests
tests/test_integration.py       — 30 tests
────────────────────────────────────────
Total                           — 129 tests
```
