# VisBench AI — API Design

## Overview

VisBench AI is a modular Python application. Each module exposes a clean Python API
that can be used programmatically or through the Streamlit dashboard.

---

## Module APIs

### 1. Generator Module (`generator/`)

#### `ChartGenerator`

```python
from generator.chart_generator import ChartGenerator

gen = ChartGenerator(output_dir="generated/")

# Generate a bar chart
task_data = gen.generate_bar_chart(seed=42, difficulty="easy")
# Returns: {"task_id", "category", "difficulty", "image_path", "source_data", "seed", "generator_version"}

# Generate a pie chart
task_data = gen.generate_pie_chart(seed=42, difficulty="medium")

# Generate a line chart
task_data = gen.generate_line_chart(seed=42, difficulty="hard")
```

#### `ShapeGenerator`

```python
from generator.shape_generator import ShapeGenerator

gen = ShapeGenerator(output_dir="generated/")
task_data = gen.generate_shapes(seed=42, difficulty="easy")
```

#### `PatternGenerator`

```python
from generator.pattern_generator import PatternGenerator

gen = PatternGenerator(output_dir="generated/")
task_data = gen.generate_pattern(seed=42, difficulty="easy")
```

#### `SeedManager`

```python
from generator.seed_manager import SeedManager

seed = SeedManager.generate_seed()         # Random seed
rng = SeedManager.get_rng(seed)            # Deterministic RNG
```

#### `ImageManager`

```python
from generator.image_manager import ImageManager

ImageManager.validate_image("path/to/image.png")  # Returns (is_valid, message)
```

---

### 2. Question Module (`questions/`)

#### `QuestionGenerator`

```python
from questions.question_generator import QuestionGenerator

qgen = QuestionGenerator()

# Generate one question from task data
q_data = qgen.generate_question(task_data)
# Returns: {"question", "answer_type", "question_type", "expected_answer"}

# Generate multiple questions
questions = qgen.generate_questions(task_data, count=3)
```

#### `DifficultyManager`

```python
from questions.difficulty_manager import DifficultyManager

dm = DifficultyManager()
dm.validate_difficulty("easy")           # Returns bool
types = dm.get_question_types("hard")    # Returns list of allowed question types
```

---

### 3. Ground Truth Module (`ground_truth/`)

#### `AnswerCalculator`

```python
from ground_truth.answer_calculator import AnswerCalculator

calc = AnswerCalculator()
result = calc.calculate_answer(task_data, question_data)
# Returns: {"ground_truth": str, "calculation_method": str, "confidence": "verified"}
```

> **CRITICAL**: Ground truth is ALWAYS calculated from source data, NEVER from an AI model.

#### `TaskValidator`

```python
from ground_truth.validator import TaskValidator

validator = TaskValidator()
result = validator.validate_task(task_data, question_data, answer_data)
# Returns: {"is_valid": bool, "validation_status": str, "issues": list[str]}

is_consistent = validator.validate_consistency(task_data, question, ground_truth)
```

---

### 4. AI Engine Module (`ai_engine/`)

#### `MockVisionAdapter`

```python
from ai_engine.mock_adapter import MockVisionAdapter

adapter = MockVisionAdapter(accuracy=0.7, error_rate=0.05, timeout_rate=0.02, seed=42)
result = adapter.evaluate(image_path, question)
# Returns: {"answer", "explanation", "confidence", "raw_response", "latency_ms", "status"}

info = adapter.get_model_info()
# Returns: {"model_name", "provider", "is_mock": True}
```

> ⚠️ Mock results are **always** clearly labeled. Never present them as real AI performance.

#### `APIVisionAdapter`

```python
from ai_engine.api_adapter import APIVisionAdapter

# Requires API key set in environment
adapter = APIVisionAdapter(provider="google", api_key="...", model="gemini-2.0-flash")
result = adapter.evaluate(image_path, question)
```

#### `PromptManager`

```python
from ai_engine.prompt_manager import PromptManager

pm = PromptManager()
system_prompt = pm.get_system_prompt()
eval_prompt = pm.get_evaluation_prompt(question)
formatted = pm.format_prompt(question, context={})
```

#### `ResponseProcessor`

```python
from ai_engine.response_processor import ResponseProcessor

rp = ResponseProcessor()
parsed = rp.parse_response(raw_text)       # Extract JSON from AI output
is_valid = rp.validate_response(parsed)    # Check required fields
```

---

### 5. Evaluator Module (`evaluator/`)

#### `AnswerChecker`

```python
from evaluator.answer_checker import AnswerChecker

checker = AnswerChecker(tolerance=0.01)
result = checker.check_answer(ai_answer, ground_truth, answer_type="text")
# Returns: {"status", "is_correct", "normalized_ai", "normalized_truth"}
```

#### `Scorer`

```python
from evaluator.scoring import Scorer

scored = Scorer.score_evaluation(check_result, latency_ms=250)
batch = Scorer.calculate_batch_score(results_list)
# Returns: {"total", "correct", "incorrect", "invalid", "accuracy", "avg_latency_ms"}
```

#### `ErrorClassifier`

```python
from evaluator.error_classifier import ErrorClassifier

category = ErrorClassifier.classify_error(task_data, ai_answer, ground_truth)
categories = ErrorClassifier.get_error_categories()
```

#### `MetricsCalculator`

```python
from evaluator.metrics import MetricsCalculator

accuracy = MetricsCalculator.calculate_accuracy(result_dicts)
cat_acc = MetricsCalculator.calculate_category_accuracy(result_dicts)
diff_acc = MetricsCalculator.calculate_difficulty_accuracy(result_dicts)
errors = MetricsCalculator.calculate_error_distribution(result_dicts)
latency = MetricsCalculator.calculate_latency_stats(result_dicts)
failures = MetricsCalculator.calculate_failure_rates(result_dicts)
```

---

### 6. Database Module (`database/`)

#### `DatabaseManager`

```python
from database.db import DatabaseManager

db = DatabaseManager(db_path="visbench.db")
db.initialize_database()     # Create all tables
conn = db.get_connection()   # Thread-local connection
db.close()
```

#### Repositories

```python
from database.repositories import TaskRepository, RunRepository, ResultRepository

task_repo = TaskRepository(db)
task_repo.save_task(task_obj)
task_repo.save_answer_key(answer_key_obj)
tasks = task_repo.get_all_tasks()
task = task_repo.get_task(task_id)

run_repo = RunRepository(db)
run_repo.create_run(run_obj)
run_repo.update_run(run_obj)
runs = run_repo.get_all_runs()

result_repo = ResultRepository(db)
result_repo.save_result(result_obj)
accuracy = result_repo.get_accuracy_by_run(run_id)
cat_acc = result_repo.get_accuracy_by_category(run_id)
```

---

### 7. Analytics Module (`analytics/`)

#### `PerformanceAnalyzer`

```python
from analytics.performance import PerformanceAnalyzer

analyzer = PerformanceAnalyzer(db)
overview = analyzer.get_overview_stats()
summary = analyzer.get_run_summary(run_id)
cat_perf = analyzer.get_category_performance(run_id)      # DataFrame
diff_perf = analyzer.get_difficulty_performance(run_id)    # DataFrame
errors = analyzer.get_error_analysis(run_id)               # DataFrame
latency = analyzer.get_latency_analysis(run_id)            # dict
```

#### `ModelComparison`

```python
from analytics.comparison import ModelComparison

comp = ModelComparison(db)
df = comp.compare_models([run_id_1, run_id_2])        # DataFrame
df = comp.compare_by_category([run_id_1, run_id_2])
df = comp.compare_by_difficulty([run_id_1, run_id_2])
h2h = comp.get_head_to_head(run_id_1, run_id_2)       # dict
```

---

### 8. Reports Module (`reports/`)

#### `ReportGenerator`

```python
from reports.report_generator import ReportGenerator

reporter = ReportGenerator(db)
csv_path = reporter.generate_csv_report(run_id, "output.csv")
json_path = reporter.generate_json_report(run_id, "output.json")
pdf_path = reporter.generate_pdf_report(run_id, "output.pdf")
```

---

## Evaluation Statuses

| Status                | Meaning                               | Counted in Accuracy? |
|-----------------------|---------------------------------------|---------------------|
| `completed_correct`   | AI answered correctly                 | Yes (numerator)     |
| `completed_incorrect` | AI answered but wrong                 | Yes (denominator)   |
| `invalid_response`    | AI returned unparseable response      | No                  |
| `api_error`           | API call failed                       | No                  |
| `timeout`             | API call timed out                    | No                  |

> **Important**: API failures and timeouts are NEVER counted as incorrect visual reasoning answers.

---

## Database Schema

```sql
tasks (task_id PK, category, difficulty, question, image_path, answer_type, seed, generator_version, created_at)
task_answer_keys (task_id PK FK→tasks, ground_truth, source_metadata, validation_status)
model_runs (run_id PK, model_name, provider, dataset_version, started_at, completed_at, status, config)
evaluation_results (result_id PK, run_id FK→model_runs, task_id FK→tasks, ai_response, normalized_response, is_correct, evaluation_status, error_category, latency_ms, scored_at, UNIQUE(run_id, task_id))
```
