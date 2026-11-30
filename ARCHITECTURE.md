# VisBench AI — Architecture Document

## System Overview

VisBench AI is organised into six logical layers, each independently testable.

| Layer | Components | Responsibilities |
|---|---|---|
| 1. User Interface | Streamlit dashboard (8 pages) | Configure, launch, explore, compare, report |
| 2. Visual Generation | Chart, shape, pattern generators; seed manager | Create images and record source data |
| 3. Question Generation | Templates; difficulty manager | Create unambiguous questions from source data |
| 4. Ground Truth | Calculator; validator; repository | Independent answer calculation; keep keys private |
| 5. AI Evaluation | Adapters; prompt manager; normalizer; scorer | Send image+question to models, compare with truth |
| 6. Analytics/Reporting | Metrics; Plotly charts; CSV/JSON/PDF exporters | Summarise performance and generate reports |

## Pipeline Flow

```
1. User selects category, difficulty, count, seed
2. Generator creates synthetic source data + renders image
3. Question engine creates question from source data
4. Ground-truth engine calculates correct answer independently
5. Validator checks image-question-answer consistency
6. Task stored with public data and PRIVATE answer key separated
7. AI adapter sends ONLY image + question to model (no answer)
8. Response processor parses model output
9. Evaluator compares response with private ground truth
10. Analytics aggregates results; failures reported separately
11. Dashboard displays results; exports benchmark artifacts
```

## Database Schema

### tasks
| Column | Type | Description |
|---|---|---|
| task_id | TEXT PK | Unique task identifier (e.g. VB-00042-BAR) |
| category | TEXT | bar_chart, pie_chart, line_chart, geometric_shapes, visual_pattern |
| difficulty | TEXT | easy, medium, hard |
| question | TEXT | Generated question text |
| image_path | TEXT | Path to generated image |
| answer_type | TEXT | text, numeric |
| seed | INTEGER | Random seed used |
| generator_version | TEXT | Version of generator code |
| created_at | TEXT | ISO timestamp |

### task_answer_keys
| Column | Type | Description |
|---|---|---|
| task_id | TEXT PK/FK | References tasks.task_id |
| ground_truth | TEXT | Independently calculated answer |
| source_metadata | TEXT (JSON) | Raw data used to generate task |
| validation_status | TEXT | valid, invalid, pending |

### model_runs
| Column | Type | Description |
|---|---|---|
| run_id | TEXT PK | Unique run identifier |
| model_name | TEXT | Name of the AI model |
| provider | TEXT | mock, google, openai |
| dataset_version | TEXT | Generator version at run time |
| started_at | TEXT | Run start timestamp |
| completed_at | TEXT | Run completion timestamp |
| status | TEXT | pending, running, completed, failed |
| config | TEXT (JSON) | Run configuration parameters |

### evaluation_results
| Column | Type | Description |
|---|---|---|
| result_id | TEXT PK | Unique result identifier |
| run_id | TEXT FK | References model_runs.run_id |
| task_id | TEXT FK | References tasks.task_id |
| ai_response | TEXT | Raw AI answer |
| normalized_response | TEXT | Normalised answer |
| is_correct | INTEGER | 1=correct, 0=incorrect, NULL=invalid |
| evaluation_status | TEXT | completed_correct, completed_incorrect, invalid_response, api_error, timeout |
| error_category | TEXT | Error classification (nullable) |
| latency_ms | REAL | Response time in milliseconds |
| scored_at | TEXT | Scoring timestamp |

**Constraint:** UNIQUE(run_id, task_id)

## Technology Stack

| Area | Technology | Version |
|---|---|---|
| Language | Python | 3.14 |
| UI | Streamlit | 1.67 |
| Image Generation | Matplotlib, Pillow | 3.11, 13.0 |
| Data Processing | NumPy, Pandas | 2.5, 3.1 |
| Visualization | Plotly | 7.2 |
| Database | SQLite | Built-in |
| Testing | Pytest | 9.2 |
| Configuration | python-dotenv | 1.2 |

## Module Design Principles

1. **Separation of concerns** — Each module has a single responsibility
2. **Dependency injection** — Repositories and adapters receive a DatabaseManager
3. **Abstract interfaces** — BaseVisionAdapter allows swapping AI providers
4. **Data isolation** — Ground truth never leaks into model-facing payloads
5. **Deterministic generation** — All randomness flows through seeded RNG instances
6. **Error separation** — API failures tracked separately from reasoning errors
