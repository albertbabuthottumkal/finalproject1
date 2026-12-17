import pytest
from embeddings.embedder import MedicalEmbedder
from retrieval.faiss_retriever import FAISSRetriever
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from fusion.query_fusion import MultimodalQueryFusion
from models.schemas import Chunk, TranscriptionResult, ImageInterpretation

def test_multimodal_retrieval_flow():
    embedder = MedicalEmbedder(provider="local")
    faiss_ret = FAISSRetriever(embedder)
    bm25_ret = BM25Retriever()
    
    c1 = Chunk("c1", "d1", "Flu Article", "Respiratory", "Src", "Fever and cough are primary influenza symptoms.", 50, 10)
    c2 = Chunk("c2", "d2", "Skin Condition", "Dermatology", "Src", "Reddish skin lesion with surface scaling dermatitis.", 50, 10)
    
    faiss_ret.build_index([c1, c2])
    bm25_ret.build_index([c1, c2])
    hybrid = HybridRetriever(faiss_ret, bm25_ret)
    fusion = MultimodalQueryFusion()
    
    # Simulate Voice + Image Query
    t_res = TranscriptionResult(transcript="I have a fever and cough", status="success")
    u_query = fusion.fuse_modalities(transcript=t_res)
    
    results, debug = hybrid.search(u_query.unified_retrieval_query, top_k_final=1)
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "c1"
