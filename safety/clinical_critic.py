"""
Clinical Critic & Safety Compliance Agent.
Implements SafetyComplianceAgentInterface to audit generated medical responses
against retrieved RAG evidence and clinical non-diagnostic / non-prescriptive rules.
"""
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from future_modules.interfaces import SafetyComplianceAgentInterface
from models.schemas import HybridSearchResult
from utils.logging import get_logger
from utils.text_utils import tokenize_medical_text

logger = get_logger(__name__)

# Patterns indicating prohibited definitive clinical diagnosis or specific prescription
PROHIBITED_DIAGNOSTIC_PATTERNS = [
    r"\byou\s+(definitely|certainly|clearly|undoubtedly)\s+have\b",
    r"\bi\s+diagnose\s+you\s+with\b",
    r"\byour\s+diagnosis\s+is\b",
    r"\bprescribe\s+you\b",
    r"\btake\s+\d+\s*(mg|ml|mcg|tablets?|capsules?)\s+(every|twice|three\s+times|once)\b",
]


@dataclass
class CriticResult:
    """Structured audit result produced by ClinicalCriticAgent."""
    is_grounded: bool
    grounding_score: float  # 0.0 to 1.0
    status: str  # 'VERIFIED', 'PARTIAL', 'UNGROUNDED'
    safety_compliant: bool
    unsupported_claims: List[str] = field(default_factory=list)
    compliance_notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_grounded": self.is_grounded,
            "grounding_score": self.grounding_score,
            "status": self.status,
            "safety_compliant": self.safety_compliant,
            "unsupported_claims": self.unsupported_claims,
            "compliance_notes": self.compliance_notes,
        }


class ClinicalCriticAgent(SafetyComplianceAgentInterface):
    """
    Secondary verification agent that audits generated LLM responses for:
    1. Non-diagnostic / non-prescriptive clinical compliance (`audit_response`).
    2. Factual grounding against retrieved Hybrid RAG context (`verify_grounding`).
    """

    def __init__(self, gemini_client: Optional[Any] = None):
        self.gemini_client = gemini_client

    def audit_response(self, response_text: str) -> bool:
        """
        Checks whether the response adheres to non-diagnostic, non-prescriptive
        clinical safety guidelines. Returns True if compliant, False otherwise.
        """
        if not response_text or not response_text.strip():
            return False

        for pattern in PROHIBITED_DIAGNOSTIC_PATTERNS:
            if re.search(pattern, response_text, re.IGNORECASE):
                logger.warning(f"Compliance violation matched pattern: {pattern}")
                return False
        return True

    def verify_grounding(
        self,
        response_text: str,
        retrieved_results: List[HybridSearchResult],
        query: str = "",
    ) -> CriticResult:
        """
        Verifies claims in `response_text` against `retrieved_results`.
        Uses Gemini LLM audit when available, with deterministic lexical fallback.
        """
        safety_ok = self.audit_response(response_text)

        if not retrieved_results:
            return CriticResult(
                is_grounded=False,
                grounding_score=0.0,
                status="UNGROUNDED",
                safety_compliant=safety_ok,
                unsupported_claims=["No retrieved medical context was available to verify claims."],
                compliance_notes="Compliance passed." if safety_ok else "Detected diagnostic/prescriptive phrasing.",
            )

        # Try Gemini-based critic audit if live client is available
        if self.gemini_client and getattr(self.gemini_client, "is_available", False) and getattr(self.gemini_client, "client", None):
            llm_result = self._llm_audit(response_text, retrieved_results, query, safety_ok)
            if llm_result is not None:
                return llm_result

        # Deterministic lexical overlap fallback
        return self._heuristic_audit(response_text, retrieved_results, safety_ok)

    def _llm_audit(
        self,
        response_text: str,
        retrieved_results: List[HybridSearchResult],
        query: str,
        safety_ok: bool,
    ) -> Optional[CriticResult]:
        """Runs a lightweight Gemini verification pass returning structured CriticResult."""
        context_snippets = "\n".join(
            f"[{i+1}] {r.chunk.title}: {r.chunk.text[:600]}"
            for i, r in enumerate(retrieved_results[:5])
        )
        audit_prompt = (
            "You are a strict Clinical Fact-Checking Critic.\n"
            "Compare the ASSISTANT RESPONSE against the RETRIEVED EVIDENCE.\n"
            "Return ONLY valid JSON with keys:\n"
            '- "grounding_score": float between 0.0 and 1.0 (fraction of factual claims supported by evidence)\n'
            '- "unsupported_claims": list of short strings (empty list [] if all medical claims are supported; ignore standard disclaimers and general advice to see a doctor)\n'
            '- "notes": brief 1-sentence audit summary\n\n'
            f"USER QUERY: {query}\n\n"
            f"RETRIEVED EVIDENCE:\n{context_snippets}\n\n"
            f"ASSISTANT RESPONSE:\n{response_text[:2000]}"
        )
        try:
            from google.genai import types
            resp = self.gemini_client.client.models.generate_content(
                model=self.gemini_client.model_name,
                contents=audit_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=350,
                ),
            )
            raw = (resp.text or "").strip() if resp else ""
            # Strip optional markdown code fences
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
            data = json.loads(raw)

            score = float(data.get("grounding_score", 0.0))
            score = max(0.0, min(1.0, round(score, 2)))
            unsupported = [str(x).strip() for x in data.get("unsupported_claims", []) if str(x).strip()]
            notes = str(data.get("notes", "")).strip()
            if not safety_ok:
                notes = f"[Compliance Warning: Diagnostic/prescriptive phrasing] {notes}".strip()

            status = "VERIFIED" if score >= 0.75 and safety_ok else ("PARTIAL" if score >= 0.4 else "UNGROUNDED")
            return CriticResult(
                is_grounded=score >= 0.75,
                grounding_score=score,
                status=status,
                safety_compliant=safety_ok,
                unsupported_claims=unsupported[:5],
                compliance_notes=notes or "Audited against retrieved medical evidence.",
            )
        except Exception as e:
            logger.warning(f"LLM critic audit failed ({e}); using deterministic lexical audit.")
            return None

    def _heuristic_audit(
        self,
        response_text: str,
        retrieved_results: List[HybridSearchResult],
        safety_ok: bool,
    ) -> CriticResult:
        """Deterministic fallback measuring lexical grounding of response sentences against evidence."""
        evidence_text = " ".join(r.chunk.text for r in retrieved_results)
        evidence_tokens = set(tokenize_medical_text(evidence_text))

        # Split response into meaningful content sentences (skip markdown headings & short boilerplate)
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", response_text)
            if len(s.strip()) > 25 and not s.strip().startswith("#") and "disclaimer" not in s.lower()
        ]

        if not sentences:
            score = 1.0 if evidence_tokens else 0.0
            status = "VERIFIED" if safety_ok and score >= 0.75 else "PARTIAL"
            return CriticResult(
                is_grounded=True,
                grounding_score=score,
                status=status,
                safety_compliant=safety_ok,
                unsupported_claims=[],
                compliance_notes="Lexical audit passed." if safety_ok else "Compliance warning: prohibited phrasing detected.",
            )

        supported_count = 0
        unsupported: List[str] = []
        for sent in sentences:
            s_tokens = set(tokenize_medical_text(sent))
            if not s_tokens:
                supported_count += 1
                continue
            overlap_ratio = len(s_tokens & evidence_tokens) / len(s_tokens)
            if overlap_ratio >= 0.25:
                supported_count += 1
            else:
                unsupported.append(sent[:140] + ("..." if len(sent) > 140 else ""))

        score = round(supported_count / len(sentences), 2)
        status = "VERIFIED" if score >= 0.75 and safety_ok else ("PARTIAL" if score >= 0.4 else "UNGROUNDED")
        notes = (
            f"Deterministic lexical audit: {supported_count}/{len(sentences)} statements aligned with retrieved context."
        )
        if not safety_ok:
            notes = f"[Compliance Warning: Diagnostic/prescriptive phrasing] {notes}"

        return CriticResult(
            is_grounded=score >= 0.75,
            grounding_score=score,
            status=status,
            safety_compliant=safety_ok,
            unsupported_claims=unsupported[:3],
            compliance_notes=notes,
        )
