# MEM1 pre-flight

Mode: mock plumbing

| Benchmark | Profile | Action | Tools | Ingest | Queries | Strict format | Empty state | Stray calls | Output | IS tokens mean/max | Length exceeded | Verdict |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| locomo | tuned | folded | empty | 50 | 10 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| locomo | tuned | folded | generic | 50 | 10 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| locomo | tuned | hidden | empty | 50 | 10 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| locomo | tuned | hidden | generic | 50 | 10 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| adamem | tuned | folded | empty | 47 | 5 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| adamem | tuned | folded | generic | 47 | 5 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| adamem | tuned | hidden | empty | 47 | 5 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| adamem | tuned | hidden | generic | 47 | 5 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| memoryagentbench | tuned | folded | empty | 22 | 10 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| memoryagentbench | tuned | folded | generic | 22 | 10 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| memoryagentbench | tuned | hidden | empty | 22 | 10 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| memoryagentbench | tuned | hidden | generic | 22 | 10 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| ama_bench | tuned | folded | empty | 49 | 10 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| ama_bench | tuned | folded | generic | 49 | 10 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| ama_bench | tuned | hidden | empty | 49 | 10 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |
| ama_bench | tuned | hidden | generic | 49 | 10 | 100.0% | 0.0% | 0.0%/0.0% | 100.0% | 8.0/8 | 0 | MOCK_PLUMBING_PASS |

Stray-call column is ingest/query. Mock results validate harness behavior only; they are not evidence of model compliance.
