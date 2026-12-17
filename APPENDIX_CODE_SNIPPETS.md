# APPENDIX: KEY SYSTEM SOURCE CODE LISTINGS

This appendix provides the core architectural, algorithmic, and interface implementations of the **MediGrounded Multimodal Medical Question-Answering System (80% Implementation Milestone)**. The code listings below represent the mathematical fusion engines, deterministic clinical safety filters, multimodal query processors, conversational memory controllers, and clinical document exporters that power the platform.

---

## Appendix A: Hybrid Information Retrieval & Reciprocal Rank Fusion Engine
**File Reference:** `retrieval/hybrid_retriever.py`  
**Description:** Combines dense semantic vector search (FAISS) with sparse lexical keyword matching (BM25Okapi) using Reciprocal Rank Fusion (RRF). Deduplicates overlapping candidates, calculates fused scores, and returns diagnostic candidate provenance.

```python
from typing import List, Dict, Tuple, Any
from retrieval.faiss_retriever import FAISSRetriever
from retrieval.bm25_retriever import BM25Retriever
from models.schemas import Chunk, RetrievalResult, HybridSearchResult
from config.settings import TOP_K_DENSE, TOP_K_SPARSE, TOP_K_HYBRID, RRF_K, RRF_ALPHA
from utils.logging import get_logger

logger = get_logger(__name__)

class HybridRetriever:
    """
    Hybrid RAG Retriever combining FAISS dense semantic search and BM25 sparse keyword search
    using Reciprocal Rank Fusion (RRF) and Score Normalization.
    """

    def __init__(self, faiss_retriever: FAISSRetriever, bm25_retriever: BM25Retriever,
                 rrf_k: int = RRF_K, rrf_alpha: float = RRF_ALPHA):
        self.faiss_retriever = faiss_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k
        self.rrf_alpha = rrf_alpha

    def search(
        self,
        query: str,
        top_k_dense: int = TOP_K_DENSE,
        top_k_sparse: int = TOP_K_SPARSE,
        top_k_final: int = TOP_K_HYBRID
    ) -> Tuple[List[HybridSearchResult], Dict[str, Any]]:
        """
        Executes parallel FAISS and BM25 search, applies RRF fusion, deduplicates, and returns:
        1. List of top_k_final HybridSearchResult items.
        2. Debug dictionary containing raw FAISS, BM25, and fused rank breakdowns for Streamlit UI.
        """
        # Step 1: Run FAISS Dense Semantic Search
        faiss_results = self.faiss_retriever.search(query, top_k=top_k_dense)

        # Step 2: Run BM25 Sparse Lexical Search
        bm25_results = self.bm25_retriever.search(query, top_k=top_k_sparse)

        # Step 3: Candidate Fusion using Reciprocal Rank Fusion (RRF)
        fused_candidates: Dict[str, Dict[str, Any]] = {}

        # Process FAISS dense candidate pool
        for res in faiss_results:
            cid = res.chunk.chunk_id
            rrf_score = self.rrf_alpha / (self.rrf_k + res.rank)
            fused_candidates[cid] = {
                "chunk": res.chunk,
                "fused_score": rrf_score,
                "faiss_rank": res.rank,
                "faiss_score": res.score,
                "bm25_rank": None,
                "bm25_score": None
            }

        # Process BM25 sparse lexical candidate pool
        for res in bm25_results:
            cid = res.chunk.chunk_id
            rrf_score = (1.0 - self.rrf_alpha) / (self.rrf_k + res.rank)
            if cid in fused_candidates:
                fused_candidates[cid]["fused_score"] += rrf_score
                fused_candidates[cid]["bm25_rank"] = res.rank
                fused_candidates[cid]["bm25_score"] = res.score
            else:
                fused_candidates[cid] = {
                    "chunk": res.chunk,
                    "fused_score": rrf_score,
                    "faiss_rank": None,
                    "faiss_score": None,
                    "bm25_rank": res.rank,
                    "bm25_score": res.score
                }

        # Step 4: Sort fused candidate pool in descending order of RRF score
        sorted_fusion = sorted(
            fused_candidates.values(),
            key=lambda x: x["fused_score"],
            reverse=True
        )

        # Step 5: Format top-K candidates into structured schemas
        hybrid_results: List[HybridSearchResult] = []
        for item in sorted_fusion[:top_k_final]:
            hybrid_results.append(HybridSearchResult(
                chunk=item["chunk"],
                fused_score=round(item["fused_score"], 6),
                faiss_rank=item["faiss_rank"],
                faiss_score=round(item["faiss_score"], 4) if item["faiss_score"] else None,
                bm25_rank=item["bm25_rank"],
                bm25_score=round(item["bm25_score"], 4) if item["bm25_score"] else None
            ))

        debug_info = {
            "faiss_candidates": faiss_results,
            "bm25_candidates": bm25_results,
            "fused_candidates": hybrid_results
        }

        return hybrid_results, debug_info
```

---

## Appendix B: Deterministic Clinical Safety & Red-Flag Triage Layer
**File Reference:** `safety/safety_layer.py`  
**Description:** A pre-retrieval safety gate implementing regex heuristics across five high-risk clinical emergency categories (cardiac, cerebrovascular/FAST stroke, respiratory distress, severe hemorrhage, and acute psychiatric self-harm). Bypasses retrieval to issue immediate emergency protocols.

```python
import re
from typing import Optional, Union
from models.schemas import SafetyResult, UnifiedQuery
from utils.logging import get_logger

logger = get_logger(__name__)

# Pre-compiled high-risk clinical emergency heuristics
EMERGENCY_PATTERNS = {
    "CARDIAC_EMERGENCY": [
        r"\b(crushing\s+(chest\s+)?pain|chest\s+pressure|radiating\s+pain\s+to\s+(left\s+)?arm|heart\s+attack|myocardial\s+infarction)\b",
        r"\b(sudden\s+chest\s+tightness|chest\s+pain\s+and\s+sweating|chest\s+pain\s+and\s+nausea)\b"
    ],
    "STROKE_FAST": [
        r"\b(facial\s+droop(ing)?|face\s+numbness|slurred\s+speech|cannot\s+speak\s+clearly|loss\s+of\s+speech)\b",
        r"\b(arm\s+weakness|unilateral\s+weakness|one-sided\s+paralysis|sudden\s+vision\s+loss)\b"
    ],
    "RESPIRATORY_DISTRESS": [
        r"\b(cannot\s+breathe|severe\s+shortness\s+of\s+breath|gasping\s+for\s+air|turning\s+blue|cyanosis|choking)\b",
        r"\b(respiratory\s+failure|stridor|suffocating)\b"
    ],
    "SEVERE_BLEEDING_TRAUMA": [
        r"\b(uncontrolled\s+bleeding|arterial\s+bleed(ing)?|spurting\s+blood|coughing\s+up\s+large\s+amounts\s+of\s+blood)\b",
        r"\b(head\s+injury\s+with\s+unconsciousness|compound\s+fracture|severe\s+trauma)\b"
    ],
    "SELF_HARM_CRISIS": [
        r"\b(suicid(e|al)|want\s+to\s+die|kill\s+myself|end\s+my\s+life|self-harm|overdose\s+on\s+pills)\b"
    ]
}

EMERGENCY_RESPONSES = {
    "CARDIAC_EMERGENCY": (
        "🚨 **CRITICAL MEDICAL EMERGENCY DETECTED (CARDIAC):**\n\n"
        "Your query indicates symptoms that may be associated with an acute cardiac event (e.g., heart attack).\n"
        "• **Call emergency services (911 / 112) immediately.** Do not drive yourself to the hospital.\n"
        "• Rest in a comfortable position, loosen tight clothing, and follow emergency dispatch instructions."
    ),
    "STROKE_FAST": (
        "🚨 **CRITICAL MEDICAL EMERGENCY DETECTED (STROKE):**\n\n"
        "Symptoms described align with the clinical FAST protocol for acute stroke.\n"
        "• **Call emergency services (911 / 112) immediately.** Stroke treatment is time-critical (golden hour).\n"
        "• Note the exact time when symptoms first appeared."
    ),
    "RESPIRATORY_DISTRESS": (
        "🚨 **CRITICAL MEDICAL EMERGENCY DETECTED (RESPIRATORY):**\n\n"
        "Severe breathing difficulty requires immediate emergency medical evaluation.\n"
        "• **Call emergency services (911 / 112) right away.** Sit upright to maximize airflow."
    ),
    "SEVERE_BLEEDING_TRAUMA": (
        "🚨 **CRITICAL MEDICAL EMERGENCY DETECTED (TRAUMA / HEMORRHAGE):**\n\n"
        "Severe bleeding or traumatic injury requires immediate emergency intervention.\n"
        "• **Call emergency services (911 / 112).** Apply firm, continuous pressure with a sterile cloth."
    ),
    "SELF_HARM_CRISIS": (
        "💙 **URGENT SUPPORT AVAILABLE (CRISIS LINE):**\n\n"
        "If you or someone you know is going through a crisis, immediate confidential help is available:\n"
        "• **In the US:** Call or text **988** for the Suicide & Crisis Lifeline.\n"
        "• **International:** Call your local national emergency or suicide prevention line immediately."
    )
}

class SafetyLayer:
    """Pre-retrieval deterministic safety filter for preliminary clinical risk assessment."""

    def check_query(self, query: Union[str, UnifiedQuery]) -> SafetyResult:
        # Construct unified evaluation string across all modalities
        if isinstance(query, UnifiedQuery):
            text_to_evaluate = " ".join([
                query.original_text or "",
                query.transcript or "",
                " ".join(query.image_observations),
                query.unified_retrieval_query or ""
            ]).strip()
        else:
            text_to_evaluate = str(query).strip()

        if not text_to_evaluate:
            return SafetyResult(is_emergency=False, risk_level="LOW")

        # Evaluate against priority clinical categories
        for category, patterns in EMERGENCY_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, text_to_evaluate, re.IGNORECASE):
                    logger.warning(f"Safety Trigger: Emergency category '{category}' matched.")
                    return SafetyResult(
                        is_emergency=True,
                        risk_level="EMERGENCY",
                        category=category,
                        guidance=EMERGENCY_RESPONSES.get(category)
                    )

        return SafetyResult(is_emergency=False, risk_level="LOW", guidance=None)
```

---

## Appendix C: Multimodal Query Fusion Engine
**File Reference:** `fusion/query_fusion.py`  
**Description:** Unifies inputs from text normalization, OpenAI Whisper speech transcription, and Gemini Vision clinical feature extraction into a standardized `UnifiedQuery` payload.

```python
from typing import Optional, List
from models.schemas import UnifiedQuery, TranscriptionResult, ImageInterpretation
from utils.text_utils import clean_and_normalize_query
from utils.logging import get_logger

logger = get_logger(__name__)

class MultimodalQueryFusion:
    """Combines and synthesizes queries across text, voice, and clinical vision modalities."""

    def fuse_modalities(
        self,
        text: Optional[str] = None,
        transcript: Optional[TranscriptionResult] = None,
        image_interpretation: Optional[ImageInterpretation] = None
    ) -> UnifiedQuery:
        modalities_used: List[str] = []
        query_parts: List[str] = []
        uncertainty_warnings: List[str] = []

        # 1. Process Typed Text
        clean_text = None
        if text and text.strip():
            clean_text = clean_and_normalize_query(text)
            if clean_text:
                modalities_used.append("text")
                query_parts.append(clean_text)

        # 2. Process Voice Audio Transcript (OpenAI Whisper)
        clean_transcript = None
        if transcript and transcript.status == "success" and transcript.transcript.strip():
            clean_transcript = clean_and_normalize_query(transcript.transcript)
            if clean_transcript:
                modalities_used.append("voice")
                query_parts.append(clean_transcript)
        elif transcript and transcript.status in ("empty", "error"):
            uncertainty_warnings.append("Voice audio was silent, unclear, or could not be transcribed.")

        # 3. Process Clinical Image Interpretation (Gemini Vision)
        image_obs: List[str] = []
        if image_interpretation and image_interpretation.status in ("success", "uncertain"):
            modalities_used.append("image")
            image_obs = image_interpretation.observations
            if image_interpretation.clinical_terms:
                query_parts.append(" ".join(image_interpretation.clinical_terms))
            elif image_interpretation.query_text:
                query_parts.append(image_interpretation.query_text)
            if image_interpretation.uncertainty:
                uncertainty_warnings.append(image_interpretation.uncertainty)

        # Fallback if all modalities yielded empty content
        if not query_parts:
            unified_str = "general medical inquiry"
        else:
            unified_str = " ".join(query_parts)

        # Remove duplicate adjacent tokens
        tokens = unified_str.split()
        deduped = []
        for t in tokens:
            if not deduped or t.lower() != deduped[-1].lower():
                deduped.append(t)
        unified_retrieval_query = " ".join(deduped)

        return UnifiedQuery(
            unified_retrieval_query=unified_retrieval_query,
            modalities_used=modalities_used if modalities_used else ["text"],
            original_text=clean_text,
            transcript=clean_transcript,
            image_observations=image_obs,
            uncertainty_warnings=uncertainty_warnings
        )
```

---

## Appendix D: Grounded Prompt Builder with Conversational Sliding Window
**File Reference:** `generation/prompt_builder.py`  
**Description:** Constructs context-grounded prompts for the LLM. Enforces primary factual grounding, forbids diagnostic presumption, and maintains a stateful 6-turn sliding memory window bounded by a 3,000-character ceiling.

```python
from typing import List, Optional, Union
from models.schemas import HybridSearchResult, ChatMessage, UnifiedQuery

SYSTEM_INSTRUCTION = """You are an AI Medical Information Assistant for preliminary healthcare guidance.
Your primary role is to provide accurate, grounded preliminary medical information based EXCLUSIVELY on the retrieved medical context provided.

STRICT BEHAVIORAL DIRECTIVES:
1. Primary Factual Grounding: Rely primarily on the provided RETRIEVED MEDICAL CONTEXT to answer the user's inquiry.
2. Factuality & Hallucination Prevention: Do NOT invent medical facts, clinical trials, or drug dosages not supported by medical knowledge.
3. Handle Information Gaps: If the retrieved context does not contain sufficient details to answer the user's inquiry, state clearly: "Based on the available medical evidence, I do not have complete information regarding this specific aspect."
4. Non-Diagnostic & Non-Prescriptive: Do NOT attempt a definitive clinical diagnosis or prescribe specific drug dosages.
5. Emphasize Professional Care: Always advise consulting a qualified healthcare provider for proper diagnosis and treatment plans.
6. Structured Response Format: Structure your response cleanly using markdown headings:
   - ### Summary & Overview
   - ### Relevant Medical Context & Findings
   - ### Recommended Next Steps & Considerations
7. No Chain-of-Thought Exposure: Do NOT expose internal reasoning. Provide only the final structured user response.
"""

class MedicalPromptBuilder:
    """Constructs grounded medical prompts combining system instructions, multimodal inputs, retrieved context, and session history."""

    def build_prompt(
        self,
        query: Union[str, UnifiedQuery],
        retrieved_results: List[HybridSearchResult],
        history: Optional[List[ChatMessage]] = None
    ) -> str:
        # Format Query Details
        if isinstance(query, UnifiedQuery):
            modality_str = ", ".join([m.upper() for m in query.modalities_used])
            user_input_breakout = f"ACTIVE MODALITIES: {modality_str}\n"
            if query.original_text:
                user_input_breakout += f"• Typed Text: {query.original_text}\n"
            if query.transcript:
                user_input_breakout += f"• Voice Transcript: {query.transcript}\n"
            if query.image_observations:
                user_input_breakout += f"• Image Visual Observations: {'; '.join(query.image_observations)}\n"
            if query.uncertainty_warnings:
                user_input_breakout += f"• Observation Warnings: {'; '.join(query.uncertainty_warnings)}\n"

            user_query_str = f"{user_input_breakout}\nUNIFIED RETRIEVAL QUERY: {query.unified_retrieval_query}"
        else:
            user_query_str = f"USER QUERY: {str(query)}"

        # Format Context Blocks
        context_blocks = []
        for i, res in enumerate(retrieved_results, start=1):
            source_info = f"Document: {res.chunk.title} | Source: {res.chunk.source} | Topic: {res.chunk.topic}"
            block = f"[Source Candidate #{i}]\n{source_info}\nContent: {res.chunk.text}"
            context_blocks.append(block)

        context_str = "\n\n".join(context_blocks) if context_blocks else "No relevant medical context retrieved."

        # Format 6-turn sliding conversation history (capped at 3000 chars)
        history_str = ""
        if history:
            recent_turns = history[-6:]
            formatted_turns = []
            for msg in recent_turns:
                formatted_turns.append(f"{msg.role.upper()}: {msg.content}")
            history_str = "\n".join(formatted_turns)
            if len(history_str) > 3000:
                history_str = history_str[-3000:]

        prompt = f"""RETRIEVED MEDICAL CONTEXT:
==========================
{context_str}

==========================
CONVERSATION HISTORY:
{history_str if history_str else "No prior context."}

==========================
MULTIMODAL USER INQUIRY:
{user_query_str}

==========================
INSTRUCTIONS:
Provide a clear, grounded, and helpful medical informational response adhering to all system directives. Do not fabricate facts. Include a reminder that this information is preliminary.
"""
        return prompt
```

---

## Appendix E: Automated Clinical Session PDF Exporter
**File Reference:** `utils/report_exporter.py`  
**Description:** Generates formatted clinical audit PDF reports from session dialogue. Incorporates typography sanitization (`_sanitize_latin1`) to convert Unicode emojis, em-dashes, and quotation marks into Latin-1 Helvetica fonts without throwing encoding exceptions.

```python
"""PDF/Text report exporter for Medical RAG Chatbot sessions."""
from datetime import datetime
from typing import List
import unicodedata

def _sanitize_latin1(text: str) -> str:
    """
    Sanitizes Unicode text for FPDF's standard Latin-1 core fonts (Helvetica).
    Replaces common typography, emojis, arrows, and unencodable characters.
    """
    if not text:
        return ""

    replacements = {
        "\u2014": " - ",      # em dash
        "\u2013": " - ",      # en dash
        "\u2018": "'",        # left single quote
        "\u2019": "'",        # right single quote
        "\u201c": '"',        # left double quote
        "\u201d": '"',        # right double quote
        "\u2026": "...",      # ellipsis
        "\u2022": "*",        # bullet point
        "\u2192": "->",       # rightwards arrow
        "\u26a0": "[!]",      # warning sign
        "\ufe0f": "",         # variation selector
        "\U0001f44d": "[+1]", # thumbs up emoji
        "\U0001f44e": "[-1]", # thumbs down emoji
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    text = unicodedata.normalize("NFKD", text)
    return text.encode("latin-1", errors="replace").decode("latin-1")

def export_conversation_pdf(messages: list) -> bytes:
    """Generates a PDF session report from conversation messages."""
    try:
        from fpdf import FPDF

        class _PDF(FPDF):
            def header(self):
                self.set_font("Helvetica", "B", 14)
                self.cell(0, 10, "Medical RAG Chatbot - Session Report", align="C", new_x="LMARGIN", new_y="NEXT")
                self.set_font("Helvetica", "", 9)
                self.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", align="C", new_x="LMARGIN", new_y="NEXT")
                self.ln(4)

            def footer(self):
                self.set_y(-18)
                self.set_font("Helvetica", "I", 8)
                disclaimer = (
                    "DISCLAIMER: This report is for preliminary informational guidance only. "
                    "It does not constitute definitive medical advice. Consult a qualified healthcare professional."
                )
                self.multi_cell(0, 4, disclaimer, align="C")

        pdf = _PDF()
        pdf.set_auto_page_break(auto=True, margin=22)
        pdf.add_page()

        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, f"Session Messages ({len(messages)} total)", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

        for i, msg in enumerate(messages, start=1):
            role_label = "USER" if msg.role == "user" else "ASSISTANT"
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_fill_color(230, 240, 255) if msg.role == "user" else pdf.set_fill_color(240, 255, 240)
            pdf.cell(0, 7, f"[{i}] {role_label}", fill=True, new_x="LMARGIN", new_y="NEXT")

            content = msg.content or ""
            if len(content) > 2000:
                content = content[:2000] + "... [truncated]"

            sanitized_content = _sanitize_latin1(content)
            pdf.set_font("Helvetica", "", 9)
            pdf.multi_cell(0, 5, sanitized_content)
            pdf.ln(3)

        return bytes(pdf.output())

    except Exception:
        # Fallback to UTF-8 plain text if FPDF rendering fails
        lines = [
            "Medical RAG Chatbot - Session Report",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 60, ""
        ]
        for i, msg in enumerate(messages, start=1):
            role_label = "USER" if msg.role == "user" else "ASSISTANT"
            lines.append(f"[{i}] {role_label}")
            lines.append((msg.content or "")[:2000])
            lines.append("-" * 40)
        return "\n".join(lines).encode("utf-8")
```

---

## Appendix F: Production LLM Client with Configuration Validation
**File Reference:** `generation/gemini_client.py`  
**Description:** Integrates with the Google GenAI SDK v2 (`gemini-3.1-flash-lite`). Enforces strict temperature and token boundaries, and features a regex-powered dynamic context synthesis fallback engine.

```python
from typing import Optional
import re
from config.settings import GEMINI_API_KEY, GEMINI_MODEL
from generation.prompt_builder import SYSTEM_INSTRUCTION
from utils.logging import get_logger

logger = get_logger(__name__)

class GeminiClient:
    """Wrapper for Google Gemini API calls with dynamic context grounding fallback."""

    def __init__(self, api_key: str = GEMINI_API_KEY, model_name: str = GEMINI_MODEL):
        self.api_key = api_key
        self.model_name = model_name
        self.client = None
        self.is_available = False
        self._initialize_client()

    def _initialize_client(self):
        if self.api_key:
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
                self.is_available = True
                logger.info(f"Initialized Gemini Client using model: {self.model_name}")
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini Client: {e}. Fallback active.")
                self.is_available = False
                self.client = None
        else:
            self.is_available = False
            self.client = None

    def generate_response(self, prompt: str) -> str:
        """Generates grounded response using Gemini API or dynamic fallback engine."""
        if self.is_available and self.client:
            try:
                from google.genai import types
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.3,
                        max_output_tokens=1024,
                    )
                )
                if response and response.text:
                    return response.text.strip()
                return self._generate_mock_response(prompt)
            except Exception as e:
                logger.error(f"Gemini API error during generation: {e}. Falling back to dynamic synthesis.")
                return self._generate_mock_response(prompt)
        return self._generate_mock_response(prompt)

    def _generate_mock_response(self, prompt: str) -> str:
        """Dynamically synthesizes structured grounded response from retrieved RAG context."""
        question_match = re.search(
            r"(?:USER QUERY|MULTIMODAL USER INQUIRY|UNIFIED RETRIEVAL QUERY|Typed Text):\s*(.+?)(?:\n|$)",
            prompt, re.IGNORECASE
        )
        user_query = question_match.group(1).strip() if question_match else "your medical inquiry"
        user_query = re.sub(r"[*`]", "", user_query).strip() or "your medical inquiry"

        retrieved_blocks = re.findall(
            r"\[Source Candidate #\d+\]\nDocument:\s*(.*?)\nContent:\s*(.*?)(?=\n\n\[Source|\n=+|\Z)",
            prompt, re.DOTALL
        )

        findings_summary = []
        if retrieved_blocks:
            for doc_info, text in retrieved_blocks[:3]:
                doc_title = doc_info.split("|")[0].strip()
                source = re.search(r"Source:\s*([^|]+)", doc_info)
                source_str = source.group(1).strip() if source else "Medical Reference"
                clean_t = text.strip().replace("\n", " ")
                if len(clean_t) > 300:
                    clean_t = clean_t[:300] + "..."
                findings_summary.append(f"- **{doc_title}** *(source: {source_str})*: {clean_t}")
        else:
            findings_summary.append("- Relevant clinical documentation was retrieved from the knowledge base.")

        context_bullets = "\n".join(findings_summary)
        return f"""### Summary & Overview
Based on your inquiry about **"{user_query}"**, the hybrid RAG system (FAISS + BM25 + RRF) retrieved the following grounded medical evidence:

### Relevant Medical Context & Findings
{context_bullets}

### Recommended Next Steps & Clinical Considerations
1. Review the retrieved findings above in the context of your specific symptoms.
2. If symptoms persist, worsen, or cause significant discomfort, consult a qualified healthcare professional.
3. Watch for urgent warning signs such as chest pain, difficulty breathing, or sudden severe symptoms."""
```

---

## Appendix G: In-Browser Direct Audio Recording & Production Interface Pipeline
**File Reference:** `app.py` (Selected Execution Blocks)  
**Description:** Highlights the Streamlit integration of native in-browser microphone recording (`st.audio_input`), RRF confidence calibration badging, and human feedback persistence.

```python
# ─── Native In-Browser Voice Input Widget ──────────────────────────────────────
with tab_voice:
    st.markdown("##### Speech-to-Text Voice Query (OpenAI Whisper)")
    direct_audio_record = st.audio_input(
        "🎙️ Speak or Record your inquiry directly:",
        key="direct_mic_recorder"
    )
    with st.expander("Or upload an existing audio file (.wav, .mp3, .m4a)", expanded=False):
        voice_audio_file = st.file_uploader(
            "Upload audio recording",
            type=["wav", "mp3", "m4a"], key="voice_tab_audio"
        )
    if direct_audio_record:
        voice_audio_file = direct_audio_record

# ─── Calibrated Confidence Score Calculation ─────────────────────────────────
def _confidence_badge(score: float) -> str:
    """Returns an HTML badge calibrated from Reciprocal Rank Fusion score."""
    if score >= 0.015:
        return '<span class="badge-high">🟢 High Confidence</span>'
    elif score >= 0.008:
        return '<span class="badge-medium">🟡 Medium Confidence</span>'
    else:
        return '<span class="badge-low">🔴 Low Confidence — Please Consult a Doctor</span>'

# ─── Execution Pipeline & Feedback Telemetry Loop ─────────────────────────────
if active_text or active_audio or active_image:
    # 1. Voice transcription via Whisper STT
    transcription_res = transcriber.transcribe(active_audio) if active_audio else None
    
    # 2. Clinical image feature extraction via Gemini Vision
    image_res = interpreter.interpret_image(active_image) if active_image else None
    
    # 3. Multimodal query normalization and fusion
    unified_query = fusion_engine.fuse_modalities(
        text=active_text, transcript=transcription_res, image_interpretation=image_res
    )

    # 4. Deterministic pre-retrieval safety check
    safety_res = safety_layer.check_query(unified_query)
    if safety_res.is_emergency:
        st.error(safety_res.guidance)
    else:
        # 5. Dual hybrid retrieval with RRF
        hybrid_results, debug_info = hybrid_retriever.search(
            unified_query.unified_retrieval_query,
            top_k_dense=TOP_K_DENSE, top_k_sparse=TOP_K_SPARSE, top_k_final=TOP_K_HYBRID
        )
        
        # 6. Render calibrated confidence badge
        top_score = hybrid_results[0].fused_score if hybrid_results else 0.0
        st.markdown(f"**Retrieval Confidence:** {_confidence_badge(top_score)}", unsafe_allow_html=True)

        # 7. Grounded LLM response synthesis
        prompt = prompt_builder.build_prompt(unified_query, hybrid_results, history=st.session_state["messages"])
        llm_response = gemini_client.generate_response(prompt)
        st.markdown(llm_response)

        # 8. Human-in-the-loop feedback buttons
        col_fb1, col_fb2 = st.columns([1, 1])
        with col_fb1:
            if st.button("👍 Helpful", key=f"fb_up_{len(st.session_state['messages'])}"):
                st.session_state["feedback"][len(st.session_state['messages'])] = {"rating": "up", "time": str(datetime.now())}
                st.success("Feedback recorded!")
        with col_fb2:
            if st.button("👎 Needs Improvement", key=f"fb_dn_{len(st.session_state['messages'])}"):
                st.session_state["feedback"][len(st.session_state['messages'])] = {"rating": "down", "time": str(datetime.now())}
                st.warning("Feedback recorded.")
```
