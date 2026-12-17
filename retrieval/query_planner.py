"""
Agentic Retrieval Planner module.
Implements RetrievalAgentInterface to decompose compound multi-part medical
queries into focused sub-queries and merge deduplicated Hybrid RAG results.
"""
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from config.settings import TOP_K_DENSE, TOP_K_HYBRID, TOP_K_SPARSE
from future_modules.interfaces import RetrievalAgentInterface
from models.schemas import HybridSearchResult
from utils.logging import get_logger

logger = get_logger(__name__)


class AgenticRetrievalPlanner(RetrievalAgentInterface):
    """
    Decomposes complex or multi-part clinical queries into 1-3 focused sub-queries
    so each part receives dedicated retrieval coverage.
    """

    def __init__(self, gemini_client: Optional[Any] = None, max_subqueries: int = 3):
        self.gemini_client = gemini_client
        self.max_subqueries = max_subqueries

    def plan_retrieval(self, query: str) -> List[str]:
        """
        Returns 1 to `max_subqueries` focused retrieval sub-queries for `query`.
        Uses Gemini decomposition when available, with a deterministic splitter fallback.
        """
        cleaned = (query or "").strip()
        if not cleaned:
            return []

        # Fast path: short single-clause queries do not need LLM decomposition
        if not self._looks_compound(cleaned):
            return [cleaned]

        if (
            self.gemini_client
            and getattr(self.gemini_client, "is_available", False)
            and getattr(self.gemini_client, "client", None)
        ):
            llm_queries = self._llm_decompose(cleaned)
            if llm_queries:
                return llm_queries

        return self._heuristic_decompose(cleaned)

    @staticmethod
    def _looks_compound(query: str) -> bool:
        q_lower = query.lower()
        if q_lower.count("?") > 1 or ";" in q_lower:
            return True
        if re.search(r"\b(and also|and what|and how|as well as)\b", q_lower):
            return True
        # Two distinct question/topic phrases joined by 'and'
        if " and " in q_lower and len(query.split()) >= 8:
            return True
        return False

    def _llm_decompose(self, query: str) -> Optional[List[str]]:
        prompt = (
            "Break this medical inquiry into 1 to 3 short, standalone search queries so each "
            "clinical concept (e.g. disease causes, drug side effects, symptoms) can be retrieved "
            "independently. Return ONLY a JSON array of strings.\n\n"
            f"QUERY: {query}"
        )
        try:
            from google.genai import types
            resp = self.gemini_client.client.models.generate_content(
                model=self.gemini_client.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=200),
            )
            raw = (resp.text or "").strip() if resp else ""
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                subqueries = [str(x).strip() for x in parsed if str(x).strip()]
                if subqueries:
                    return subqueries[: self.max_subqueries]
        except Exception as e:
            logger.warning(f"LLM query decomposition failed ({e}); using heuristic splitter.")
        return None

    def _heuristic_decompose(self, query: str) -> List[str]:
        parts = re.split(r"\?\s+|;\s+|\band\s+(?=(?:what|how|why|when|can|are|is|do|side\s+effects|treatment|causes)\b)", query, flags=re.IGNORECASE)
        subqueries = [p.strip(" ?.") for p in parts if len(p.strip(" ?.")) >= 6]
        if not subqueries:
            return [query]
        # Deduplicate while preserving order
        seen = set()
        unique: List[str] = []
        for sq in subqueries:
            key = sq.lower()
            if key not in seen:
                seen.add(key)
                unique.append(sq)
        return unique[: self.max_subqueries]

    def retrieve_planned(
        self,
        query: str,
        hybrid_retriever: Any,
        top_k_dense: int = TOP_K_DENSE,
        top_k_sparse: int = TOP_K_SPARSE,
        top_k_final: int = TOP_K_HYBRID,
    ) -> Tuple[List[HybridSearchResult], Dict[str, Any]]:
        """
        Plans sub-queries, runs `hybrid_retriever.search()` for each, and merges
        unique chunks sorted by best fused_score.
        """
        subqueries = self.plan_retrieval(query)
        if not subqueries:
            return [], {"faiss_candidates": [], "bm25_candidates": [], "fused_candidates": [], "subqueries": []}

        if len(subqueries) == 1:
            results, debug = hybrid_retriever.search(
                subqueries[0],
                top_k_dense=top_k_dense,
                top_k_sparse=top_k_sparse,
                top_k_final=top_k_final,
            )
            debug["subqueries"] = subqueries
            return results, debug

        merged: Dict[str, HybridSearchResult] = {}
        all_faiss = []
        all_bm25 = []
        per_sub_k = max(top_k_final, 5)

        for sq in subqueries:
            res_list, dbg = hybrid_retriever.search(
                sq,
                top_k_dense=top_k_dense,
                top_k_sparse=top_k_sparse,
                top_k_final=per_sub_k,
            )
            all_faiss.extend(dbg.get("faiss_candidates", []))
            all_bm25.extend(dbg.get("bm25_candidates", []))
            for item in res_list:
                cid = item.chunk.chunk_id
                if cid not in merged or item.fused_score > merged[cid].fused_score:
                    merged[cid] = item

        sorted_results = sorted(merged.values(), key=lambda x: x.fused_score, reverse=True)[:top_k_final]
        debug_info = {
            "faiss_candidates": all_faiss[: top_k_dense * len(subqueries)],
            "bm25_candidates": all_bm25[: top_k_sparse * len(subqueries)],
            "fused_candidates": sorted_results,
            "subqueries": subqueries,
        }
        return sorted_results, debug_info
