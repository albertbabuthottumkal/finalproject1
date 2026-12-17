import pytest
from models.schemas import Chunk
from embeddings.embedder import MedicalEmbedder
from retrieval.faiss_retriever import FAISSRetriever
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever

def test_hybrid_rrf_fusion():
    embedder = MedicalEmbedder(provider="local")
    faiss_ret = FAISSRetriever(embedder)
    bm25_ret = BM25Retriever()
    
    c1 = Chunk("c1", "d1", "Dehydration", "Topic", "Src", "Dehydration causes thirst, dark urine, and dry mouth.", 50, 10)
    c2 = Chunk("c2", "d2", "Hypertension", "Topic", "Src", "High blood pressure DASH diet low sodium.", 50, 10)
    
    faiss_ret.build_index([c1, c2])
    bm25_ret.build_index([c1, c2])
    
    hybrid = HybridRetriever(faiss_ret, bm25_ret)
    results, debug_info = hybrid.search("thirst dry mouth dehydration", top_k_dense=2, top_k_sparse=2, top_k_final=1)
    
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "c1"
    assert "faiss_candidates" in debug_info
    assert "bm25_candidates" in debug_info
    assert "fused_candidates" in debug_info
