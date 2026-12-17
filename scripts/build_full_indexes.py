"""
Resumable, batched index builder for full 216,102-chunk MedQuAD corpus.
Reads already-processed chunks from data/processed/medical_chunks.json,
checkpoints embeddings every 5,000 chunks, and builds FAISS + BM25 indexes.
"""
import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    BM25_INDEX_PATH,
    CHUNKS_METADATA_PATH,
    FAISS_INDEX_PATH,
    INDEX_DIR,
    LOCAL_EMBEDDING_MODEL,
    PROCESSED_JSON_PATH,
)
from models.schemas import Chunk
from retrieval.bm25_retriever import BM25Retriever
from utils.logging import get_logger

logger = get_logger("FullIndexBuilder")

BATCH_SAVE_SIZE = 5000
ENCODE_BATCH_SIZE = 128


def load_chunks() -> list[Chunk]:
    logger.info(f"Loading chunks from {PROCESSED_JSON_PATH} ...")
    with open(PROCESSED_JSON_PATH, "r", encoding="utf-8") as f:
        raw_chunks = json.load(f)

    chunks = [
        Chunk(
            chunk_id=item["chunk_id"],
            doc_id=item["doc_id"],
            title=item["title"],
            topic=item["topic"],
            source=item["source"],
            text=item["text"],
            char_count=item["char_count"],
            word_count=item["word_count"],
            metadata=item.get("metadata", {}),
        )
        for item in raw_chunks
    ]
    logger.info(f"Loaded {len(chunks):,} chunks.")
    return chunks


def build_embeddings_resumable(chunks: list[Chunk], ckpt_emb_path: Path, ckpt_idx_path: Path) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    total = len(chunks)
    logger.info(f"Loading SentenceTransformer model: {LOCAL_EMBEDDING_MODEL}")
    model = SentenceTransformer(LOCAL_EMBEDDING_MODEL)
    dim = model.get_embedding_dimension()

    start_idx = 0
    if ckpt_emb_path.exists() and ckpt_idx_path.exists():
        start_idx = int(ckpt_idx_path.read_text().strip())
        embeddings = np.load(ckpt_emb_path, mmap_mode="r+")
        if embeddings.shape == (total, dim) and 0 < start_idx <= total:
            logger.info(f"Resuming embedding from checkpoint: {start_idx:,}/{total:,}")
        else:
            start_idx = 0

    if start_idx == 0:
        # Pre-allocate memory-mapped array on disk so RAM stays low and checkpoints are instant
        embeddings = np.lib.format.open_memmap(
            str(ckpt_emb_path), mode="w+", dtype=np.float32, shape=(total, dim)
        )
        ckpt_idx_path.write_text("0")

    t0 = time.time()
    for pos in range(start_idx, total, BATCH_SAVE_SIZE):
        end = min(pos + BATCH_SAVE_SIZE, total)
        texts = [c.text for c in chunks[pos:end]]
        vecs = model.encode(
            texts,
            batch_size=ENCODE_BATCH_SIZE,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        embeddings[pos:end] = vecs
        embeddings.flush()
        ckpt_idx_path.write_text(str(end))

        elapsed = time.time() - t0
        done_session = end - start_idx
        rate = done_session / max(elapsed, 0.1)
        remaining = (total - end) / max(rate, 0.1)
        logger.info(
            f"Embedded {end:,}/{total:,} ({100.0 * end / total:.1f}%) | "
            f"{rate:.1f} chunks/s | ETA: {remaining / 60:.1f} min"
        )

    return np.array(embeddings, dtype=np.float32)


def main():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_emb_path = INDEX_DIR / "_emb_checkpoint.npy"
    ckpt_idx_path = INDEX_DIR / "_emb_checkpoint_idx.txt"

    chunks = load_chunks()

    # 1. Build FAISS index
    logger.info("=== Step 1/2: Building FAISS Index ===")
    embeddings_np = build_embeddings_resumable(chunks, ckpt_emb_path, ckpt_idx_path)
    dim = embeddings_np.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings_np)
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    with open(CHUNKS_METADATA_PATH, "wb") as f:
        pickle.dump(chunks, f)
    logger.info(f"Saved FAISS index ({index.ntotal:,} vectors) -> {FAISS_INDEX_PATH}")

    # Clean up checkpoints once FAISS index is persisted
    for p in (ckpt_emb_path, ckpt_idx_path):
        if p.exists():
            p.unlink()

    # 2. Build BM25 index
    logger.info("=== Step 2/2: Building BM25 Index ===")
    bm25_ret = BM25Retriever()
    bm25_ret.build_index(chunks)
    bm25_ret.save_index(BM25_INDEX_PATH)

    # 3. Save kb_info.json for Streamlit sidebar
    kb_info = {
        "total_chunks": f"{len(chunks):,} chunks",
        "last_indexed": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "embedding_model": LOCAL_EMBEDDING_MODEL,
        "source": "Sagarika-Singh-99/medical-rag-corpus",
    }
    (INDEX_DIR / "kb_info.json").write_text(json.dumps(kb_info, indent=2))
    logger.info(f"Saved kb_info.json -> {INDEX_DIR / 'kb_info.json'}")
    logger.info("=== Full Corpus Scaling Complete! ===")


if __name__ == "__main__":
    main()
