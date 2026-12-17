import pytest
from fusion.query_fusion import MultimodalQueryFusion
from models.schemas import TranscriptionResult, ImageInterpretation

def test_fusion_all_modalities():
    fusion = MultimodalQueryFusion()
    t_res = TranscriptionResult(transcript="It is very itchy", status="success")
    i_res = ImageInterpretation(observations=["Localized rash"], query_text="reddish rash scaling", status="success")
    
    u_query = fusion.fuse_modalities(text="This appeared yesterday.", transcript=t_res, image_interpretation=i_res)
    
    assert "text" in u_query.modalities_used
    assert "voice" in u_query.modalities_used
    assert "image" in u_query.modalities_used
    assert "appeared yesterday" in u_query.unified_retrieval_query
    assert "itchy" in u_query.unified_retrieval_query
    assert "reddish rash scaling" in u_query.unified_retrieval_query

def test_fusion_text_only():
    fusion = MultimodalQueryFusion()
    u_query = fusion.fuse_modalities(text="fever and cough")
    assert u_query.modalities_used == ["text"]
    assert "fever and cough" in u_query.unified_retrieval_query
