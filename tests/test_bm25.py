import pytest
from models.schemas import Chunk
from retrieval.bm25_retriever import BM25Retriever

def test_bm25_retrieval():
    c1 = Chunk("c1", "d1", "Flu", "Topic", "Src", "Influenza causes high fever, severe cough, and sore throat.", 50, 10)
    c2 = Chunk("c2", "d2", "Migraine", "Topic", "Src", "Migraine causes severe headache and sensitivity to light.", 50, 10)
    
    bm25 = BM25Retriever()
    bm25.build_index([c1, c2])
    
    results = bm25.search("fever cough", top_k=2)
    assert len(results) > 0
    assert results[0].chunk.chunk_id == "c1"
    assert results[0].retrieval_type == "bm25"
