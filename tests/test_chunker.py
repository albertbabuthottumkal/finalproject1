import pytest
from models.schemas import Document
from ingestion.chunker import ParagraphChunker

def test_paragraph_chunker_metadata():
    doc = Document(
        id="doc_test",
        title="Test Flu Article",
        topic="Respiratory",
        source="WebMD Test",
        content="Paragraph one about flu symptoms.\n\nParagraph two about flu treatments."
    )
    chunker = ParagraphChunker(chunk_size=200, chunk_overlap=20)
    chunks = chunker.chunk_document(doc)
    
    assert len(chunks) >= 1
    for c in chunks:
        assert c.doc_id == "doc_test"
        assert c.title == "Test Flu Article"
        assert c.topic == "Respiratory"
        assert c.source == "WebMD Test"
        assert c.char_count > 0
        assert c.word_count > 0
