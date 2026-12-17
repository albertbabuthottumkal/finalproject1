import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.schemas import Chunk
from embeddings.embedder import MedicalEmbedder
from retrieval.faiss_retriever import FAISSRetriever
from retrieval.bm25_retriever import BM25Retriever
from config.settings import PROCESSED_JSON_PATH
from utils.logging import get_logger

logger = get_logger("BuildIndexesScript")

def main():
    logger.info("=== Starting Index Generation Pipeline (FAISS + BM25) ===")

    # 1. Check if processed chunks JSON exists; if not, suggest running ingest script first
    if not PROCESSED_JSON_PATH.exists():
        logger.warning(f"Processed chunks not found at {PROCESSED_JSON_PATH}. Running ingestion script first...")
        from scripts.ingest import main as run_ingest
        run_ingest()

    with open(PROCESSED_JSON_PATH, 'r', encoding='utf-8') as f:
        raw_chunks = json.load(f)

    chunks = []
    for item in raw_chunks:
        chunks.append(Chunk(
            chunk_id=item["chunk_id"],
            doc_id=item["doc_id"],
            title=item["title"],
            topic=item["topic"],
            source=item["source"],
            text=item["text"],
            char_count=item["char_count"],
            word_count=item["word_count"],
            metadata=item.get("metadata", {})
        ))

    logger.info(f"Loaded {len(chunks)} chunks for indexing.")

    # 2. Build & Save FAISS Index
    embedder = MedicalEmbedder()
    faiss_retriever = FAISSRetriever(embedder)
    faiss_retriever.build_index(chunks)
    faiss_retriever.save_index()

    # 3. Build & Save BM25 Index
    bm25_retriever = BM25Retriever()
    bm25_retriever.build_index(chunks)
    bm25_retriever.save_index()

    logger.info("=== FAISS & BM25 Indexes Built and Persisted Successfully ===")

if __name__ == "__main__":
    main()
