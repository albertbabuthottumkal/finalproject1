from typing import List, Dict, Tuple, Any
from retrieval.faiss_retriever import FAISSRetriever
from retrieval.bm25_retriever import BM25Retriever
from models.schemas import Chunk, RetrievalResult, HybridSearchResult
from config.settings import TOP_K_DENSE, TOP_K_SPARSE, TOP_K_HYBRID, RRF_K, RRF_ALPHA
from utils.logging import get_logger

logger = get_logger(__name__)

class HybridRetriever:
    """
    Hybrid RAG Retriever combining FAISS dense semantic search and BM25 sparse keyword search
    using Reciprocal Rank Fusion (RRF) and Score Normalization.
    """

    def __init__(self, faiss_retriever: FAISSRetriever, bm25_retriever: BM25Retriever,
                 rrf_k: int = RRF_K, rrf_alpha: float = RRF_ALPHA):
        self.faiss_retriever = faiss_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k
        self.rrf_alpha = rrf_alpha

    def search(
        self,
        query: str,
        top_k_dense: int = TOP_K_DENSE,
        top_k_sparse: int = TOP_K_SPARSE,
        top_k_final: int = TOP_K_HYBRID
    ) -> Tuple[List[HybridSearchResult], Dict[str, Any]]:
        """
        Executes parallel FAISS and BM25 search, applies RRF fusion, deduplicates, and returns:
        1. List of top_k_final HybridSearchResult items.
        2. Debug dictionary containing raw FAISS, BM25, and fused rank breakdowns for Streamlit UI.
        """
        # Step 1: Run FAISS Dense Search
        faiss_results = self.faiss_retriever.search(query, top_k=top_k_dense)

        # Step 2: Run BM25 Sparse Search
        bm25_results = self.bm25_retriever.search(query, top_k=top_k_sparse)

        # Step 3: Candidate Fusion using Reciprocal Rank Fusion (RRF)
        fused_candidates: Dict[str, Dict[str, Any]] = {}

        # Process FAISS results
        for res in faiss_results:
            cid = res.chunk.chunk_id
            rrf_score = self.rrf_alpha / (self.rrf_k + res.rank)
            fused_candidates[cid] = {
                "chunk": res.chunk,
                "fused_score": rrf_score,
                "faiss_rank": res.rank,
                "faiss_score": res.score,
                "bm25_rank": None,
                "bm25_score": None
            }

        # Process BM25 results
        for res in bm25_results:
            cid = res.chunk.chunk_id
            rrf_score = (1.0 - self.rrf_alpha) / (self.rrf_k + res.rank)
            if cid in fused_candidates:
                fused_candidates[cid]["fused_score"] += rrf_score
                fused_candidates[cid]["bm25_rank"] = res.rank
                fused_candidates[cid]["bm25_score"] = res.score
            else:
                fused_candidates[cid] = {
                    "chunk": res.chunk,
                    "fused_score": rrf_score,
                    "faiss_rank": None,
                    "faiss_score": None,
                    "bm25_rank": res.rank,
                    "bm25_score": res.score
                }

        # Convert to list and sort by fused score
        sorted_fusion = sorted(
            fused_candidates.values(),
            key=lambda x: x["fused_score"],
            reverse=True
        )

        # Create HybridSearchResult objects
        hybrid_results: List[HybridSearchResult] = []
        for item in sorted_fusion[:top_k_final]:
            hybrid_results.append(HybridSearchResult(
                chunk=item["chunk"],
                fused_score=round(item["fused_score"], 6),
                faiss_rank=item["faiss_rank"],
                faiss_score=round(item["faiss_score"], 4) if item["faiss_score"] else None,
                bm25_rank=item["bm25_rank"],
                bm25_score=round(item["bm25_score"], 4) if item["bm25_score"] else None
            ))

        # Build debug output dictionary for UI visualization
        debug_info = {
            "faiss_candidates": faiss_results,
            "bm25_candidates": bm25_results,
            "fused_candidates": hybrid_results
        }

        return hybrid_results, debug_info
