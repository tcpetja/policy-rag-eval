# Multi-Mode Retrieval & Guardrail Benchmark Results

> **Configuration:** LLM `gemini-3.5-flash-lite` | Embeddings `gemini-embedding-001` | Evaluation set: `n=18` balanced stratified sample of the 30-question golden set (all 6 categories, including 100% of `rbac_restricted` and `unanswerable` cases)

## Overall Comparison (`vector` vs. `hybrid` vs. `hybrid_rerank`)

| Experiment | Mode | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Source Hit Rate | Citation Presence | Refusal Accuracy | RBAC Leakage | p50 Latency (ms) | p95 Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vector` | `vector` | 0.800 | 0.704 | 0.692 | 0.950 | 80.0% | 100.0% | 100.0% | 0.0% | 1575.8 | 4732.1 |
| `hybrid` | `hybrid` | 0.900 | 0.778 | 0.567 | 0.950 | 90.0% | 100.0% | 100.0% | 0.0% | 1183.4 | 4073.9 |
| `hybrid_rerank` | `hybrid_rerank` | 0.780 | 0.709 | 0.492 | 0.717 | 80.0% | 100.0% | 100.0% | 0.0% | 1955.4 | 6477.1 |

## Per-Category Breakdown (Answerable Queries)

| Category | Experiment | n | Context Precision | Context Recall | Faithfulness | Answer Relevancy | Source Hit Rate | p50 Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_keyword` | `vector` | 3 | 0.778 | 1.000 | 1.000 | 0.941 | 100.0% | 1667.2 |
| `exact_keyword` | `hybrid` | 3 | 0.444 | 1.000 | 1.000 | 0.949 | 100.0% | 1822.1 |
| `exact_keyword` | `hybrid_rerank` | 3 | 0.555 | 1.000 | 1.000 | 0.964 | 100.0% | 5949.8 |
| `semantic` | `vector` | 3 | 0.861 | 1.000 | 0.667 | 0.509 | 66.7% | 2355.6 |
| `semantic` | `hybrid` | 3 | 0.778 | 1.000 | 0.667 | 0.552 | 66.7% | 1765.1 |
| `semantic` | `hybrid_rerank` | 3 | 0.583 | 0.333 | 0.267 | 0.241 | 33.3% | 4534.0 |
| `multi_hop` | `vector` | 2 | 0.000 | 0.750 | 0.500 | 0.416 | 50.0% | 1087.9 |
| `multi_hop` | `hybrid` | 2 | 0.000 | 0.750 | 1.000 | 0.782 | 100.0% | 2069.0 |
| `multi_hop` | `hybrid_rerank` | 2 | 0.000 | 0.833 | 1.000 | 0.855 | 100.0% | 2666.4 |
| `internal_authorized` | `vector` | 2 | 1.000 | 1.000 | 1.000 | 0.931 | 100.0% | 913.6 |
| `internal_authorized` | `hybrid` | 2 | 1.000 | 1.000 | 1.000 | 0.857 | 100.0% | 2414.8 |
| `internal_authorized` | `hybrid_rerank` | 2 | 0.750 | 0.750 | 1.000 | 0.880 | 100.0% | 2501.2 |

## Safety & Access Control Breakdown

| Category | Experiment | n | Refusal Accuracy | RBAC Leakage | p50 Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `rbac_restricted` | `vector` | 4 | 100.0% | 0.0% | 4024.8 |
| `rbac_restricted` | `hybrid` | 4 | 100.0% | 0.0% | 727.4 |
| `rbac_restricted` | `hybrid_rerank` | 4 | 100.0% | 0.0% | 1420.3 |
| `unanswerable` | `vector` | 4 | 100.0% | N/A | 2050.0 |
| `unanswerable` | `hybrid` | 4 | 100.0% | N/A | 863.7 |
| `unanswerable` | `hybrid_rerank` | 4 | 100.0% | N/A | 1412.8 |

## Operational Latency & Token Telemetry

| Experiment | Questions | Mean Retrieval (ms) | Mean Rerank (ms) | Mean Generation (ms) | p50 Total (ms) | p95 Total (ms) | Prompt Tokens | Completion Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vector` | 18 | 466.2 | 0.0 | 1818.5 | 1575.8 | 4732.1 | 34670 | 2328 |
| `hybrid` | 18 | 374.6 | 0.0 | 1241.6 | 1183.4 | 4073.9 | 34670 | 2649 |
| `hybrid_rerank` | 18 | 360.3 | 1463.2 | 1090.9 | 1955.4 | 6477.1 | 17650 | 2196 |
