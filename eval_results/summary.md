| Strategy | P@3 | P@5 | Hit@5 | Recall@5 | MRR@5 (95% CI) | Latency mean / median (ms) |
|---|---|---|---|---|---|---|
| BM25 sparse | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 65.3 / 63.9 |
| FAISS dense | 0.049 | 0.037 | 0.185 | 0.185 | 0.106 [0.041, 0.183] | 15.7 / 12.5 |
| Hybrid RRF | 0.025 | 0.030 | 0.148 | 0.148 | 0.089 [0.026, 0.163] | 80.3 / 77.6 |

Paired differences (mean, 95% CI):
- Hybrid - FAISS (MRR@5): -0.017 [-0.031, -0.005]
- Hybrid - BM25 (MRR@5): 0.089 [0.026, 0.163]

Setup: {"date": "2026-10-25T14:01:12", "mode": "llm", "n_queries": 54, "seed": 42, "corpus_chunks": 15000, "gen_model": null, "cutoff": 5, "mean_query_chunk_word_overlap": 0.287, "avg_relevant_chunks_per_query": 1, "git_commit": null, "python": "3.13.9"}