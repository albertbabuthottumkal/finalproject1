import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion.loader import DocumentLoader
from ingestion.cleaner import TextCleaner
from ingestion.chunker import ParagraphChunker
from config.settings import RAW_DATA_DIR, PROCESSED_JSON_PATH
from utils.logging import get_logger

logger = get_logger("IngestScript")

def main():
    logger.info("=== Starting Medical Document Ingestion Pipeline ===")
    
    # 1. Load Raw Documents
    loader = DocumentLoader()
    raw_file = RAW_DATA_DIR / "sample_medical_kb.json"
    
    if not raw_file.exists():
        logger.error(f"Raw data file not found at {raw_file}")
        return

    documents = loader.load_json(raw_file)
    logger.info(f"Loaded {len(documents)} raw documents.")

    # 2. Clean Document Text
    cleaner = TextCleaner()
    for doc in documents:
        doc.content = cleaner.clean(doc.content)

    # 3. Chunk Documents
    chunker = ParagraphChunker()
    chunks = chunker.chunk_documents(documents)

    # 4. Serialize to Processed JSON
    serialized_chunks = []
    for c in chunks:
        serialized_chunks.append({
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "title": c.title,
            "topic": c.topic,
            "source": c.source,
            "text": c.text,
            "char_count": c.char_count,
            "word_count": c.word_count,
            "metadata": c.metadata
        })

    with open(PROCESSED_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(serialized_chunks, f, indent=2)

    logger.info(f"Successfully processed and saved {len(chunks)} chunks to {PROCESSED_JSON_PATH}")

if __name__ == "__main__":
    main()
