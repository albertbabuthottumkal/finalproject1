import pytest
from models.schemas import Chunk, HybridSearchResult
from generation.prompt_builder import MedicalPromptBuilder

def test_prompt_builder_grounding():
    builder = MedicalPromptBuilder()
    chunk = Chunk("c1", "d1", "Flu Article", "Respiratory", "WebMD", "Fever and sore throat are influenza symptoms.", 40, 8)
    h_result = HybridSearchResult(chunk=chunk, fused_score=0.016, faiss_rank=1, faiss_score=0.8, bm25_rank=1, bm25_score=2.5)
    
    prompt = builder.build_prompt("What are flu symptoms?", [h_result])
    
    assert "Flu Article" in prompt
    assert "Fever and sore throat are influenza symptoms." in prompt
    assert "USER QUERY:" in prompt
    assert "RETRIEVED MEDICAL CONTEXT:" in prompt
