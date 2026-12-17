import pickle
from pathlib import Path
from typing import List, Tuple, Union
import faiss
import numpy as np

from embeddings.embedder import MedicalEmbedder
from models.schemas import Chunk, RetrievalResult
from config.settings import FAISS_INDEX_PATH, CHUNKS_METADATA_PATH, TOP_K_DENSE
from utils.logging import get_logger

logger = get_logger(__name__)

class FAISSRetriever:
    """Dense semantic vector retriever using FAISS."""

    def __init__(self, embedder: MedicalEmbedder):
        self.embedder = embedder
        self.index = None
        self.chunks: List[Chunk] = []

    def build_index(self, chunks: List[Chunk]):
        """Generates embeddings for all chunks and builds an L2 FAISS index."""
        if not chunks:
            logger.warning("No chunks provided to build FAISS index.")
            return

        self.chunks = chunks
        texts = [c.text for c in chunks]
        logger.info(f"Generating embeddings for {len(texts)} chunks for FAISS index...")
        
        embeddings = self.embedder.embed_documents(texts)
        embeddings_np = np.array(embeddings, dtype=np.float32)

        dimension = embeddings_np.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings_np)

        logger.info(f"FAISS index built successfully with {self.index.ntotal} vectors of dimension {dimension}.")

    def save_index(self, index_path: Union[str, Path] = FAISS_INDEX_PATH, metadata_path: Union[str, Path] = CHUNKS_METADATA_PATH):
        """Serializes FAISS index and chunk metadata to disk."""
        if self.index is None:
            logger.error("Cannot save index: FAISS index is not built.")
            return

        index_p = Path(index_path)
        meta_p = Path(metadata_path)

        faiss.write_index(self.index, str(index_p))
        with open(meta_p, 'wb') as f:
            pickle.dump(self.chunks, f)
        
        logger.info(f"Saved FAISS index to {index_p} and chunks metadata to {meta_p}")

    def load_index(self, index_path: Union[str, Path] = FAISS_INDEX_PATH, metadata_path: Union[str, Path] = CHUNKS_METADATA_PATH) -> bool:
        """Loads FAISS index and chunk metadata from disk."""
        index_p = Path(index_path)
        meta_p = Path(metadata_path)

        if not index_p.exists() or not meta_p.exists():
            logger.warning(f"FAISS index or metadata missing at {index_p}")
            return False

        try:
            self.index = faiss.read_index(str(index_p))
            with open(meta_p, 'rb') as f:
                self.chunks = pickle.load(f)
            logger.info(f"Successfully loaded FAISS index with {self.index.ntotal} items from disk.")
            return True
        except Exception as e:
            logger.error(f"Error loading FAISS index: {e}")
            return False

    def search(self, query: str, top_k: int = TOP_K_DENSE) -> List[RetrievalResult]:
        """Searches FAISS vector index using query embedding and returns ranked RetrievalResults."""
        if self.index is None or not self.chunks:
            logger.warning("FAISS search called but index is empty or not loaded.")
            return []

        query_vec = self.embedder.embed_text(query)
        query_np = np.array([query_vec], dtype=np.float32)

        k = min(top_k, self.index.ntotal)
        distances, indices = self.index.search(query_np, k)

        results: List[RetrievalResult] = []
        for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            # Convert L2 distance to normalized similarity score range [0, 1]
            similarity_score = float(1.0 / (1.0 + dist))
            
            results.append(RetrievalResult(
                chunk=chunk,
                score=similarity_score,
                retrieval_type="faiss",
                rank=rank
            ))

        return results
