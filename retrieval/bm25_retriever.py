import pickle
from pathlib import Path
from typing import List, Union
from rank_bm25 import BM25Okapi

from models.schemas import Chunk, RetrievalResult
from utils.text_utils import tokenize_medical_text
from config.settings import BM25_INDEX_PATH, TOP_K_SPARSE
from utils.logging import get_logger

logger = get_logger(__name__)

class BM25Retriever:
    """Sparse lexical keyword retriever using BM25Okapi."""

    def __init__(self):
        self.bm25 = None
        self.chunks: List[Chunk] = []

    def build_index(self, chunks: List[Chunk]):
        """Tokenizes chunk texts and constructs BM25 index."""
        if not chunks:
            logger.warning("No chunks provided to build BM25 index.")
            return

        self.chunks = chunks
        corpus_tokens = [tokenize_medical_text(c.text) for c in chunks]
        
        self.bm25 = BM25Okapi(corpus_tokens)
        logger.info(f"BM25 index built successfully for {len(chunks)} document chunks.")

    def save_index(self, path: Union[str, Path] = BM25_INDEX_PATH):
        """Saves BM25 index and chunk data to disk."""
        if self.bm25 is None:
            logger.error("Cannot save BM25 index: index is not built.")
            return

        p = Path(path)
        with open(p, 'wb') as f:
            pickle.dump({"bm25": self.bm25, "chunks": self.chunks}, f)
        logger.info(f"Saved BM25 index and chunks to {p}")

    def load_index(self, path: Union[str, Path] = BM25_INDEX_PATH) -> bool:
        """Loads BM25 index from disk."""
        p = Path(path)
        if not p.exists():
            logger.warning(f"BM25 index file not found at {p}")
            return False

        try:
            with open(p, 'rb') as f:
                data = pickle.load(f)
            self.bm25 = data["bm25"]
            self.chunks = data["chunks"]
            logger.info(f"Successfully loaded BM25 index with {len(self.chunks)} chunks from disk.")
            return True
        except Exception as e:
            logger.error(f"Error loading BM25 index: {e}")
            return False

    def search(self, query: str, top_k: int = TOP_K_SPARSE) -> List[RetrievalResult]:
        """Tokenizes query string and returns Top-K keyword matches with BM25 scores."""
        if self.bm25 is None or not self.chunks:
            logger.warning("BM25 search called but index is empty or not loaded.")
            return []

        query_tokens = tokenize_medical_text(query)
        if not query_tokens:
            query_tokens = query.lower().split()

        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results: List[RetrievalResult] = []
        for rank, idx in enumerate(top_indices, start=1):
            score = float(scores[idx])
            # Only include if score > 0 or top rank
            if score <= 0 and rank > 1:
                continue

            results.append(RetrievalResult(
                chunk=self.chunks[idx],
                score=score,
                retrieval_type="bm25",
                rank=rank
            ))

        return results
