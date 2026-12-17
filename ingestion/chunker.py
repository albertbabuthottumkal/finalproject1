from typing import List
from models.schemas import Document, Chunk
from config.settings import CHUNK_SIZE, CHUNK_OVERLAP
from utils.logging import get_logger

logger = get_logger(__name__)

class ParagraphChunker:
    """
    Paragraph-aware document chunking engine.
    
    Why Chunking is Required in RAG Architecture:
    --------------------------------------------
    1. Retrieval Granularity: Standard vector search operates best on focused semantic units (paragraphs/sections).
       Embedding entire multi-page documents dilutes specific symptoms, drug names, or specific contraindications.
    2. LLM Context Window Constraints: Passing huge documents exceeds token budgets and introduces 'Lost in the Middle' retrieval degradation.
    3. Precise Citation & Metadata: Chunking allows exact pin-point citation of source paragraphs in the Streamlit UI.
    """

    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, doc: Document) -> List[Chunk]:
        """Splits a single document into metadata-preserved paragraph chunks."""
        text = doc.content.strip()
        if not text:
            return []

        # Split into initial paragraph blocks
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        chunks: List[Chunk] = []
        current_chunk_text = ""
        chunk_counter = 1

        for para in paragraphs:
            # If paragraph itself exceeds max size, split it by character/sentence boundaries
            if len(para) > self.chunk_size:
                # Flush existing buffer
                if current_chunk_text:
                    c = self._create_chunk(doc, current_chunk_text, chunk_counter)
                    chunks.append(c)
                    chunk_counter += 1
                    current_chunk_text = ""

                # Sub-split long paragraph
                sub_parts = self._split_long_paragraph(para)
                for part in sub_parts:
                    c = self._create_chunk(doc, part, chunk_counter)
                    chunks.append(c)
                    chunk_counter += 1
                continue

            # If adding this paragraph exceeds chunk size, finalize current chunk
            if len(current_chunk_text) + len(para) + 2 > self.chunk_size:
                if current_chunk_text:
                    c = self._create_chunk(doc, current_chunk_text, chunk_counter)
                    chunks.append(c)
                    chunk_counter += 1
                    
                    # Create overlap buffer from previous chunk end
                    overlap_len = min(self.chunk_overlap, len(current_chunk_text))
                    current_chunk_text = current_chunk_text[-overlap_len:] + " " + para
                else:
                    current_chunk_text = para
            else:
                if current_chunk_text:
                    current_chunk_text += "\n\n" + para
                else:
                    current_chunk_text = para

        # Add remaining text
        if current_chunk_text.strip():
            c = self._create_chunk(doc, current_chunk_text, chunk_counter)
            chunks.append(c)

        return chunks

    def chunk_documents(self, docs: List[Document]) -> List[Chunk]:
        """Chunks a list of documents."""
        all_chunks = []
        for doc in docs:
            doc_chunks = self.chunk_document(doc)
            all_chunks.extend(doc_chunks)
        logger.info(f"Chunked {len(docs)} documents into {len(all_chunks)} paragraph chunks.")
        return all_chunks

    def _split_long_paragraph(self, text: str) -> List[str]:
        """Sub-splits overly long paragraphs into sentence/character blocks."""
        sentences = text.split('. ')
        sub_chunks = []
        curr = ""
        for s in sentences:
            sentence_str = s + "." if not s.endswith('.') else s
            if len(curr) + len(sentence_str) + 1 > self.chunk_size:
                if curr:
                    sub_chunks.append(curr.strip())
                curr = sentence_str
            else:
                curr = (curr + " " + sentence_str).strip()
        if curr.strip():
            sub_chunks.append(curr.strip())
        return sub_chunks

    def _create_chunk(self, doc: Document, text: str, chunk_index: int) -> Chunk:
        """Helper to instantiate Chunk object with preserved metadata."""
        cleaned_text = text.strip()
        return Chunk(
            chunk_id=f"{doc.id}_chunk_{chunk_index}",
            doc_id=doc.id,
            title=doc.title,
            topic=doc.topic,
            source=doc.source,
            text=cleaned_text,
            char_count=len(cleaned_text),
            word_count=len(cleaned_text.split()),
            metadata=doc.metadata
        )
