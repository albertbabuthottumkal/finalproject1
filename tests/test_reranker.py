from models.schemas import Chunk, HybridSearchResult
from retrieval.reranker import CrossEncoderReranker


def _cand(cid: str, text: str, score: float) -> HybridSearchResult:
    return HybridSearchResult(
        chunk=Chunk(
            chunk_id=cid,
            doc_id=cid,
            title=cid,
            topic="general",
            source="medquad",
            text=text,
            char_count=len(text),
            word_count=len(text.split()),
        ),
        fused_score=score,
    )


def test_reranker_reorders_by_cross_encoder_scores():
    class _FakeCrossEncoder:
        def predict(self, pairs):
            # Give higher score to passage mentioning 'side effects'
            return [0.95 if "side effects" in p[1].lower() else 0.15 for p in pairs]

    reranker = CrossEncoderReranker(model=_FakeCrossEncoder())
    cands = [
        _cand("c1", "Migraine causes include genetics.", 0.016),
        _cand("c2", "Sumatriptan side effects include tingling and flushing.", 0.010),
    ]
    out = reranker.rerank("sumatriptan side effects", cands, top_k=2)
    assert [x.chunk.chunk_id for x in out] == ["c2", "c1"]


def test_reranker_fallback_when_model_unavailable():
    reranker = CrossEncoderReranker(model=None)
    reranker._load_attempted = True  # simulate offline/unavailable model
    cands = [_cand("c1", "First", 0.02), _cand("c2", "Second", 0.01)]
    out = reranker.rerank("query", cands, top_k=1)
    assert len(out) == 1
    assert out[0].chunk.chunk_id == "c1"
