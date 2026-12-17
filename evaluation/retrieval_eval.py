import json
from pathlib import Path
from typing import Dict, Any, List
from config.settings import BASE_DIR
from retrieval.faiss_retriever import FAISSRetriever
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from models.schemas import EvaluationResult
from utils.logging import get_logger

logger = get_logger(__name__)

class RetrievalEvaluator:
    """Evaluates Precision@K, Recall@K, and MRR for FAISS, BM25, and Hybrid RRF retrievers."""

    def __init__(self, hybrid_retriever: HybridRetriever):
        self.hybrid_retriever = hybrid_retriever

    def evaluate(self, eval_dataset_path: Path = BASE_DIR / "data" / "eval" / "retrieval_eval_dataset.json", top_k: int = 3) -> List[EvaluationResult]:
        """Runs evaluation over ground truth queries."""
        if not eval_dataset_path.exists():
            logger.warning(f"Evaluation dataset missing at {eval_dataset_path}")
            return []

        with open(eval_dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)

        queries = dataset.get("retrieval_queries", [])
        if not queries:
            return []

        methods = ["FAISS", "BM25", "Hybrid RRF"]
        results_map = {m: {"p": [], "r": [], "mrr": []} for m in methods}

        for item in queries:
            q_text = item["query"]
            expected_docs = set(item["expected_doc_ids"])

            # 1. FAISS
            faiss_res = self.hybrid_retriever.faiss_retriever.search(q_text, top_k=top_k)
            faiss_doc_ids = [r.chunk.doc_id for r in faiss_res]
            p, r, mrr = self._calculate_metrics(faiss_doc_ids, expected_docs, top_k)
            results_map["FAISS"]["p"].append(p)
            results_map["FAISS"]["r"].append(r)
            results_map["FAISS"]["mrr"].append(mrr)

            # 2. BM25
            bm25_res = self.hybrid_retriever.bm25_retriever.search(q_text, top_k=top_k)
            bm25_doc_ids = [r.chunk.doc_id for r in bm25_res]
            p, r, mrr = self._calculate_metrics(bm25_doc_ids, expected_docs, top_k)
            results_map["BM25"]["p"].append(p)
            results_map["BM25"]["r"].append(r)
            results_map["BM25"]["mrr"].append(mrr)

            # 3. Hybrid RRF
            hybrid_res, _ = self.hybrid_retriever.search(q_text, top_k_final=top_k)
            hybrid_doc_ids = [r.chunk.doc_id for r in hybrid_res]
            p, r, mrr = self._calculate_metrics(hybrid_doc_ids, expected_docs, top_k)
            results_map["Hybrid RRF"]["p"].append(p)
            results_map["Hybrid RRF"]["r"].append(r)
            results_map["Hybrid RRF"]["mrr"].append(mrr)

        eval_results: List[EvaluationResult] = []
        for method in methods:
            avg_p = sum(results_map[method]["p"]) / len(queries) if queries else 0.0
            avg_r = sum(results_map[method]["r"]) / len(queries) if queries else 0.0
            avg_mrr = sum(results_map[method]["mrr"]) / len(queries) if queries else 0.0

            eval_results.append(EvaluationResult(
                category="retrieval",
                metric_name=f"{method} Precision@{top_k}",
                score=round(avg_p, 4),
                details={"method": method, "recall": round(avg_r, 4), "mrr": round(avg_mrr, 4)}
            ))

        return eval_results

    def _calculate_metrics(self, retrieved_doc_ids: List[str], expected_doc_ids: set, top_k: int):
        hits = [doc_id in expected_doc_ids for doc_id in retrieved_doc_ids]
        num_hits = sum(hits)
        
        precision = num_hits / top_k if top_k > 0 else 0.0
        recall = num_hits / len(expected_doc_ids) if expected_doc_ids else 0.0

        mrr = 0.0
        for rank, hit in enumerate(hits, start=1):
            if hit:
                mrr = 1.0 / rank
                break

        return precision, recall, mrr
