"""
HuggingFace Medical RAG Corpus Ingestion Script
Dataset: Sagarika-Singh-99/medical-rag-corpus (final_corpus.pkl)
216,102 pre-chunked medical QA rows from MedQuAD and related sources.

Usage:
    python scripts/ingest_hf.py              # Default: 15,000 chunks
    python scripts/ingest_hf.py --limit 5000  # Custom limit
    python scripts/ingest_hf.py --all         # All 216K (slow, ~2-3 hrs embedding)
"""
import json
import sys
import argparse
import pickle
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.schemas import Chunk
from embeddings.embedder import MedicalEmbedder
from retrieval.faiss_retriever import FAISSRetriever
from retrieval.bm25_retriever import BM25Retriever
from config.settings import PROCESSED_JSON_PATH, INDEX_DIR
from utils.logging import get_logger

logger = get_logger("HF_Ingest")

HF_REPO   = "Sagarika-Singh-99/medical-rag-corpus"
HF_FILE   = "final_corpus.pkl"
DEFAULT_LIMIT = 15_000   # Reasonable default for a demo build


def download_corpus() -> "pd.DataFrame":
    """Download final_corpus.pkl from HuggingFace Hub."""
    logger.info(f"Downloading {HF_FILE} from HuggingFace: {HF_REPO} ...")
    from huggingface_hub import hf_hub_download
    import pandas as pd

    path = hf_hub_download(
        repo_id=HF_REPO,
        filename=HF_FILE,
        repo_type="dataset"
    )
    logger.info(f"Downloaded to: {path}")
    with open(path, "rb") as f:
        df = pickle.load(f)

    logger.info(f"Corpus loaded - {len(df):,} rows, columns: {list(df.columns)}")
    return df


def df_to_chunks(df, limit: int | None = None) -> list:
    """Convert DataFrame rows to Chunk objects, optionally capped at `limit`."""
    if limit and limit < len(df):
        logger.info(f"Limiting to {limit:,} rows out of {len(df):,} total.")
        df = df.iloc[:limit].copy()

    chunks = []
    for _, row in df.iterrows():
        text = str(row.get("text", "")).strip()
        if not text or len(text) < 20:
            continue

        doc_id   = str(row.get("doc_id", f"hf_{_}"))
        title    = str(row.get("title", "Medical Article")).strip() or "Medical Article"
        source   = str(row.get("source", "medquad")).strip()
        category = str(row.get("category", "general")).strip()

        chunk = Chunk(
            chunk_id  = f"hf_{doc_id}",
            doc_id    = doc_id,
            title     = title,
            topic     = category,
            source    = source,
            text      = text,
            char_count = len(text),
            word_count = len(text.split()),
            metadata  = {"category": category, "source": source}
        )
        chunks.append(chunk)

    logger.info(f"Converted {len(chunks):,} valid chunks from {len(df):,} rows.")
    return chunks


def save_processed_json(chunks: list):
    """Serialize chunks to the standard processed JSON path."""
    PROCESSED_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    serialized = []
    for c in chunks:
        serialized.append({
            "chunk_id":   c.chunk_id,
            "doc_id":     c.doc_id,
            "title":      c.title,
            "topic":      c.topic,
            "source":     c.source,
            "text":       c.text,
            "char_count": c.char_count,
            "word_count": c.word_count,
            "metadata":   c.metadata,
        })
    with open(PROCESSED_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(serialized, f, indent=2)
    logger.info(f"Saved {len(chunks):,} chunks -> {PROCESSED_JSON_PATH}")


def build_indexes(chunks: list):
    """Build and persist FAISS + BM25 indexes from chunks."""
    logger.info("Building FAISS dense index...")
    embedder       = MedicalEmbedder()
    faiss_ret      = FAISSRetriever(embedder)
    faiss_ret.build_index(chunks)
    faiss_ret.save_index()
    logger.info("FAISS index saved.")

    logger.info("Building BM25 sparse index...")
    bm25_ret = BM25Retriever()
    bm25_ret.build_index(chunks)
    bm25_ret.save_index()
    logger.info("BM25 index saved.")


def main():
    parser = argparse.ArgumentParser(description="Ingest HuggingFace medical-rag-corpus")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT,
                        help=f"Max chunks to index (default: {DEFAULT_LIMIT})")
    parser.add_argument("--all", action="store_true",
                        help="Index all 216K rows (very slow)")
    args = parser.parse_args()

    limit = None if args.all else args.limit

    logger.info("=== HuggingFace Medical RAG Corpus Ingestion ===")
    logger.info(f"Target: {'ALL rows' if limit is None else f'{limit:,} rows'}")

    # 1. Download
    df = download_corpus()

    # 2. Convert to chunks
    chunks = df_to_chunks(df, limit=limit)
    if not chunks:
        logger.error("No valid chunks produced. Aborting.")
        sys.exit(1)

    # 3. Save processed JSON
    save_processed_json(chunks)

    # 4. Build FAISS + BM25 indexes
    build_indexes(chunks)

    logger.info("=== Ingestion complete! ===")
    logger.info(f"Indexed {len(chunks):,} medical QA chunks from {HF_REPO}")
    logger.info("Restart the Streamlit app to use the new knowledge base.")


if __name__ == "__main__":
    main()
