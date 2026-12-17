| Strategy | P@3 | P@5 | Hit@5 | Recall@5 | MRR@5 (95% CI) | Latency mean / median (ms) |
|---|---|---|---|---|---|---|
| BM25 sparse | 0.227 | 0.162 | 0.810 | 0.810 | 0.577 [0.522, 0.629] | 34.3 / 30.1 |
| FAISS dense | 0.292 | 0.185 | 0.925 | 0.925 | 0.753 [0.707, 0.800] | 18.0 / 16.1 |
| Hybrid RRF | 0.277 | 0.183 | 0.915 | 0.915 | 0.722 [0.673, 0.770] | 48.8 / 44.9 |

Paired differences (mean, 95% CI):
- Hybrid - FAISS (MRR@5): -0.031 [-0.072, 0.009]
- Hybrid - BM25 (MRR@5): 0.145 [0.105, 0.186]

Setup: {"date": "2026-10-25T13:20:32", "mode": "original", "n_queries": 200, "seed": 42, "corpus_chunks": 15000, "gen_model": null, "cutoff": 5, "mean_query_chunk_word_overlap": 1.0, "avg_relevant_chunks_per_query": 1, "git_commit": null, "python": "3.13.9"}