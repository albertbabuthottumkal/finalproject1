import pytest
from models.schemas import Chunk
from embeddings.embedder import MedicalEmbedder
from retrieval.faiss_retriever import FAISSRetriever

def test_faiss_retrieval():
    embedder = MedicalEmbedder(provider="local")
    faiss_ret = FAISSRetriever(embedder)
    
    c1 = Chunk("c1", "d1", "Diabetes", "Endocrinology", "Src", "Metformin is an oral medication for type 2 diabetes.", 50, 10)
    c2 = Chunk("c2", "d2", "Asthma", "Pulmonology", "Src", "Inhalers relaxation airway muscles during asthma attack.", 50, 10)
    
    faiss_ret.build_index([c1, c2])
    results = faiss_ret.search("blood sugar diabetes medication", top_k=1)
    
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "c1"
    assert results[0].retrieval_type == "faiss"
    assert results[0].score > 0
