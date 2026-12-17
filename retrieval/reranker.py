"""
Cross-Encoder Reranker module.
Implements CrossEncoderRerankerInterface to re-score top Hybrid RAG candidates
by jointly encoding (query, passage) pairs before LLM generation.
"""
from typing import Any, List, Optional

from future_modules.interfaces import CrossEncoderRerankerInterface
from models.schemas import HybridSearchResult
from utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker(CrossEncoderRerankerInterface):
    """
    Re-ranks HybridSearchResult candidates using a SentenceTransformers CrossEncoder.
    Loads lazily and falls back to input RRF order if the model cannot be loaded.
    """

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL, model: Optional[Any] = None):
        self.model_name = model_name
        self._model = model
        self._load_attempted = model is not None

    def _ensure_model(self) -> Optional[Any]:
        if self._model is not None:
            return self._model
        if self._load_attempted:
            return None
        self._load_attempted = True
        try:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading CrossEncoder reranker model: {self.model_name}")
            self._model = CrossEncoder(self.model_name)
            logger.info("CrossEncoder reranker loaded successfully.")
        except Exception as e:
            logger.warning(f"CrossEncoder unavailable ({e}); preserving original RRF order.")
            self._model = None
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[HybridSearchResult],
        top_k: Optional[int] = None,
    ) -> List[HybridSearchResult]:
        """
        Re-scores `candidates` jointly with `query` and returns them sorted best-first.
        """
        if not candidates or not query or not query.strip():
            return candidates[:top_k] if top_k else candidates

        model = self._ensure_model()
        if model is None:
            return candidates[:top_k] if top_k else candidates

        try:
            pairs = [(query, c.chunk.text[:1000]) for c in candidates]
            scores = model.predict(pairs)
            scored = sorted(
                zip(candidates, scores),
                key=lambda x: float(x[1]),
                reverse=True,
            )
            reranked = [item[0] for item in scored]
            return reranked[:top_k] if top_k else reranked
        except Exception as e:
            logger.warning(f"CrossEncoder prediction failed ({e}); keeping RRF order.")
            return candidates[:top_k] if top_k else candidates
