# DARE: Deadline-Aware Collaborative Resource Recommendation

Source code for the paper:

> *DARE: Deadline-Aware Collaborative Resource Recommendation for Predefined Job DAGs in the Cloud*

## Repository Structure

```
DARE/
├── job_performance_model.py   # Job-level performance modeling & cold-start support (Section 4.1, 6)
├── runtime_predictor.py       # DAG-level event-driven simulation (Section 4.2)
├── backlog_analyzer.py        # Backlog probability analysis (Section 5)
├── resource_recommender.py    # Resource downscaling recommendation (Section 5)
├── utils.py                   # Utility functions (Var(max(X,c)), time parsing, etc.)
└── __init__.py
```

### Mapping to Paper Components

| Module | Paper Section | Description |
|--------|--------------|-------------|
| `JobPerformanceModel` | §4.1 | Extended Ernest model with effective resource estimation, adaptive truncation, and mean-variance dual regression |
| `RuntimePredictor` | §4.2 | Event-driven DAG execution simulation with dynamic concurrency tracking and variance propagation |
| `BacklogAnalyzer` | §5 | Backlog probability computation: P(T_DAG > DDL) from predicted N(μ, σ²) |
| `ResourceRecommender` | §5 | Progressive downscaling search with adaptive tolerance for minimum-cost CU configuration |
| Cold-start support | §6 | Desensitized cross-tenant knowledge sharing, KNN retrieval, and reference-point scaling; implemented in `JobPerformanceModel` |

## Quick Start

### 1. Train the Performance Model

```python
from dare import JobPerformanceModel

records = [
    {
        "round_id": "round_001",
        "cu_config": {"default_queue": 48},
        "jobs": [
            {
                "job_id": "q1",
                "queue": "default_queue",
                "start_time": "2025-01-01T10:00:00",
                "end_time": "2025-01-01T10:05:30",
                "plan": {"nodes": [...]}
            },
            ...
        ]
    },
    ...  # more rounds with different CU configs
]

model = JobPerformanceModel.train(records)

# Incremental training with new execution data
model = model.incremental_train(new_records)
```

### 2. Predict DAG Execution Time

```python
from dare import RuntimePredictor

pipeline_info = [
    {
        "jobs": [
            {"job_id": "q1", "queue": "default_queue",
             "schedule_time": "2025-01-01T10:00:00", "predecessors": []},
            {"job_id": "q2", "queue": "default_queue",
             "schedule_time": "2025-01-01T10:00:00", "predecessors": ["q1"]}
        ]
    }
]

predictor = RuntimePredictor(pipeline_info, cu_config={"default_queue": 32})
end_time, variance = predictor.predict(model)
```

### 3. Analyze Backlog Probability

```python
from dare import BacklogAnalyzer

deadline_info = [
    {"job_id": "all", "deadline": "2025-01-01T10:35:00"}
]

analyzer = BacklogAnalyzer(pipeline_info, {"default_queue": 32}, deadline_info)
backlog = analyzer.analyze(model)
# [{"job_id": "all", "probability": 0.12}]
```

### 4. Resource Recommendation

```python
from dare import ResourceRecommender

deadline_info = [
    {"job_id": "all", "deadline": "2025-01-01T10:35:00", "risk_tolerance": 0.05}
]

recommender = ResourceRecommender(pipeline_info, deadline_info, cu_step=4)
result = recommender.recommend(model, initial_cu=64, min_cu=16)
# {"default_queue": 28}
```

### 5. Cross-Tenant Knowledge Sharing

```python
# Tenant A: export desensitized knowledge
model_a = JobPerformanceModel.train(records_a)
model_a.export_knowledge("knowledge_a.npz")

# Tenant B: import and use for cold-start
model_b = JobPerformanceModel.train(records_b)
model_b.import_knowledge("knowledge_a.npz")

# Now model_b can predict cold-start jobs using shared knowledge
result = model_b.predict("new_job", max_cu=32, concurrent_jobs=1.0,
                         input_data_volume=2.5)
```

### 6. Model Persistence

```python
model.save("model.pkl")
model = JobPerformanceModel.load("model.pkl")
```

## Requirements

- Python >= 3.8
- numpy
- networkx
- scikit-learn
