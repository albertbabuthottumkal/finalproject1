import types as pytypes
from models.schemas import Chunk, HybridSearchResult
from safety.clinical_critic import ClinicalCriticAgent


def _make_evidence():
    chunk = Chunk(
        chunk_id="c1",
        doc_id="d1",
        title="Vertigo Overview",
        topic="neurology",
        source="medquad",
        text=(
            "Benign paroxysmal positional vertigo (BPPV) causes brief episodes of dizziness "
            "triggered by head position changes. Inner ear calcium crystals become dislodged. "
            "Treatment often includes the Epley maneuver performed by a clinician."
        ),
        char_count=200,
        word_count=30,
    )
    return [HybridSearchResult(chunk=chunk, fused_score=0.016)]


def test_audit_response_compliance():
    critic = ClinicalCriticAgent()
    assert critic.audit_response("Dizziness may be related to inner ear issues. Please consult a doctor.") is True
    assert critic.audit_response("You definitely have benign paroxysmal positional vertigo.") is False
    assert critic.audit_response("Take 500 mg twice daily for seven days.") is False
    assert critic.audit_response("") is False


def test_verify_grounding_fallback_grounded_vs_ungrounded():
    critic = ClinicalCriticAgent()
    evidence = _make_evidence()

    grounded = (
        "Benign paroxysmal positional vertigo causes brief episodes of dizziness during head position changes. "
        "Inner ear calcium crystals become dislodged and the Epley maneuver may help."
    )
    res_ok = critic.verify_grounding(grounded, evidence, "what causes dizziness")
    assert res_ok.is_grounded is True
    assert res_ok.grounding_score >= 0.75
    assert res_ok.status == "VERIFIED"
    assert res_ok.safety_compliant is True

    ungrounded = (
        "Drinking alkaline moon water cures spinal alignment issues overnight. "
        "Quantum crystal bracelets eliminate migraines permanently."
    )
    res_bad = critic.verify_grounding(ungrounded, evidence, "what causes dizziness")
    assert res_bad.is_grounded is False
    assert res_bad.grounding_score < 0.4
    assert res_bad.status == "UNGROUNDED"
    assert len(res_bad.unsupported_claims) >= 1


def test_verify_grounding_empty_evidence():
    critic = ClinicalCriticAgent()
    res = critic.verify_grounding("Some medical claim.", [], "query")
    assert res.is_grounded is False
    assert res.grounding_score == 0.0
    assert res.status == "UNGROUNDED"


def test_verify_grounding_with_mock_gemini():
    class _FakeModels:
        def generate_content(self, model, contents, config):
            return pytypes.SimpleNamespace(
                text='```json\n{"grounding_score": 0.92, "unsupported_claims": [], "notes": "Well supported by BPPV passage."}\n```'
            )

    fake_gemini = pytypes.SimpleNamespace(
        is_available=True,
        model_name="gemini-3.1-flash-lite",
        client=pytypes.SimpleNamespace(models=_FakeModels()),
    )
    critic = ClinicalCriticAgent(gemini_client=fake_gemini)
    res = critic.verify_grounding("BPPV causes dizziness with head movement.", _make_evidence(), "dizziness")
    assert res.is_grounded is True
    assert res.grounding_score == 0.92
    assert res.status == "VERIFIED"
    assert res.compliance_notes == "Well supported by BPPV passage."
