import types as pytypes
from models.schemas import Chunk, HybridSearchResult
from retrieval.query_planner import AgenticRetrievalPlanner


def _res(cid: str, score: float) -> HybridSearchResult:
    return HybridSearchResult(
        chunk=Chunk(
            chunk_id=cid,
            doc_id=cid,
            title=cid,
            topic="neurology",
            source="medquad",
            text=f"Content for {cid}",
            char_count=15,
            word_count=3,
        ),
        fused_score=score,
    )


def test_planner_single_vs_compound_heuristic():
    planner = AgenticRetrievalPlanner()
    assert planner.plan_retrieval("What causes migraines?") == ["What causes migraines?"]

    compound = planner.plan_retrieval(
        "What causes migraines and what are the side effects of sumatriptan?"
    )
    assert len(compound) == 2
    assert "migraines" in compound[0].lower()
    assert "sumatriptan" in compound[1].lower()


def test_planner_with_mock_gemini():
    class _FakeModels:
        def generate_content(self, model, contents, config):
            return pytypes.SimpleNamespace(
                text='["causes of migraines", "side effects of sumatriptan"]'
            )

    fake_gemini = pytypes.SimpleNamespace(
        is_available=True,
        model_name="gemini-3.1-flash-lite",
        client=pytypes.SimpleNamespace(models=_FakeModels()),
    )
    planner = AgenticRetrievalPlanner(gemini_client=fake_gemini)
    out = planner.plan_retrieval(
        "What causes migraines and what are the side effects of sumatriptan?"
    )
    assert out == ["causes of migraines", "side effects of sumatriptan"]


def test_retrieve_planned_merges_and_deduplicates():
    class _FakeHybrid:
        def search(self, query, top_k_dense=5, top_k_sparse=5, top_k_final=5):
            if "migraine" in query.lower():
                r = [_res("c1", 0.016), _res("c2", 0.010)]
            else:
                r = [_res("c2", 0.015), _res("c3", 0.014)]
            return r, {"faiss_candidates": [], "bm25_candidates": [], "fused_candidates": r}

    planner = AgenticRetrievalPlanner()
    results, debug = planner.retrieve_planned(
        "What causes migraines and what are the side effects of sumatriptan?",
        hybrid_retriever=_FakeHybrid(),
        top_k_final=5,
    )
    ids = [r.chunk.chunk_id for r in results]
    assert ids == ["c1", "c2", "c3"]
    assert results[1].fused_score == 0.015  # kept higher score for c2
    assert len(debug["subqueries"]) == 2
