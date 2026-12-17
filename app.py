import time
import json
import re
from datetime import datetime
from pathlib import Path
import streamlit as st
from PIL import Image

from config.settings import (
    EMBEDDING_PROVIDER, GEMINI_MODEL, LOCAL_EMBEDDING_MODEL,
    TOP_K_DENSE, TOP_K_SPARSE, TOP_K_HYBRID, GEMINI_API_KEY
)
from embeddings.embedder import MedicalEmbedder
from retrieval.faiss_retriever import FAISSRetriever
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import CrossEncoderReranker
from retrieval.query_planner import AgenticRetrievalPlanner
from safety.safety_layer import MedicalSafetyLayer
from safety.clinical_critic import ClinicalCriticAgent
from voice.transcriber import VoiceTranscriber
from image.interpreter import ImageInterpreter
from fusion.query_fusion import MultimodalQueryFusion
from generation.prompt_builder import MedicalPromptBuilder
from generation.gemini_client import GeminiClient
from evaluation.benchmark_runner import run_all_evaluations
from models.schemas import ChatMessage, UnifiedQuery, TranscriptionResult, ImageInterpretation
from utils.text_utils import clean_text
from utils.report_exporter import export_conversation_pdf, export_conversation_fhir

# ─── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Enhanced Multimodal Medical Chatbot",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.1rem;
    }
    .sub-header {
        font-size: 1.05rem;
        font-weight: 500;
        color: #475569;
        margin-bottom: 1.2rem;
    }
    .pipeline-step {
        background-color: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 0.5rem 0.75rem;
        margin-bottom: 0.75rem;
        font-size: 0.88rem;
        color: #334155;
    }
    .confidence-high { background:#16a34a;color:white;padding:2px 10px;border-radius:12px;font-size:0.82rem;font-weight:600; }
    .confidence-medium { background:#d97706;color:white;padding:2px 10px;border-radius:12px;font-size:0.82rem;font-weight:600; }
    .confidence-low { background:#dc2626;color:white;padding:2px 10px;border-radius:12px;font-size:0.82rem;font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "api_key" not in st.session_state:
    st.session_state["api_key"] = GEMINI_API_KEY or ""
if "feedback" not in st.session_state:
    st.session_state["feedback"] = {}
if "analytics" not in st.session_state:
    st.session_state["analytics"] = {
        "total_queries": 0,
        "response_times": [],
        "modality_counts": {},
        "faiss_scores": [],
        "bm25_scores": [],
        "rrf_scores": [],
        "emergency_count": 0,
        "topics": [],
    }
if "suggested_query" not in st.session_state:
    st.session_state["suggested_query"] = None

# ─── Cache only the heavy RAG infrastructure (no API clients) ─────────────────
@st.cache_resource(show_spinner="Initializing RAG Engine & Vector Indexes...")
def load_rag_system():
    embedder = MedicalEmbedder()
    faiss_ret = FAISSRetriever(embedder)
    bm25_ret = BM25Retriever()
    if not faiss_ret.load_index() or not bm25_ret.load_index():
        from scripts.build_indexes import main as build_all_indexes
        build_all_indexes()
        faiss_ret.load_index()
        bm25_ret.load_index()
    hybrid_ret = HybridRetriever(faiss_ret, bm25_ret)
    reranker = CrossEncoderReranker()
    safety_layer = MedicalSafetyLayer()
    transcriber = VoiceTranscriber()
    fusion_engine = MultimodalQueryFusion()
    prompt_builder = MedicalPromptBuilder()
    return hybrid_ret, reranker, safety_layer, transcriber, fusion_engine, prompt_builder

try:
    hybrid_retriever, reranker, safety_layer, transcriber, fusion_engine, prompt_builder = load_rag_system()
    system_ready = True
except Exception as e:
    system_ready = False
    init_error = str(e)

# ─── API clients are NOT cached — built fresh each render from session key ─────
current_api_key = st.session_state["api_key"]
gemini_client = GeminiClient(api_key=current_api_key)
interpreter = ImageInterpreter(api_key=current_api_key)
clinical_critic = ClinicalCriticAgent(gemini_client=gemini_client)
query_planner = AgenticRetrievalPlanner(gemini_client=gemini_client)


# ─── Helper: Generate Query Suggestions via Gemini ────────────────────────────
def _generate_suggestions(query: str) -> list:
    """Calls a lightweight Gemini prompt to generate 3 follow-up question suggestions."""
    suggestion_prompt = (
        f'Given this medical query: "{query}", suggest 3 short follow-up questions '
        "a patient might ask. Return as a numbered list only."
    )
    try:
        raw = gemini_client.generate_response(suggestion_prompt)
        # Parse numbered list: "1. ...\n2. ...\n3. ..."
        suggestions = []
        for line in raw.strip().splitlines():
            m = re.match(r"^\s*\d+[\.\)]\s*(.+)", line)
            if m:
                suggestions.append(m.group(1).strip())
        return suggestions[:3]
    except Exception:
        return []


# ─── Helper: Confidence Badge HTML ────────────────────────────────────────────
def _confidence_badge(top_score: float) -> str:
    if top_score > 0.015:
        return '<span class="confidence-high">🟢 High Confidence</span>'
    elif top_score > 0.008:
        return '<span class="confidence-medium">🟡 Medium Confidence</span>'
    else:
        return '<span class="confidence-low">🔴 Low Confidence</span>'


def _render_critic_audit(audit: dict):
    """Renders Clinical Critic grounding badge and expandable audit details."""
    if not audit:
        return
    status = audit.get("status", "PARTIAL")
    pct = int(round(audit.get("grounding_score", 0.0) * 100))
    if status == "VERIFIED":
        badge = f'<span class="confidence-high">🛡️ Critic: Verified ({pct}%)</span>'
    elif status == "PARTIAL":
        badge = f'<span class="confidence-medium">⚠️ Critic: Partial ({pct}%)</span>'
    else:
        badge = f'<span class="confidence-low">❗ Critic: Low Grounding ({pct}%)</span>'

    st.markdown(f"**Clinical Critic Audit:** {badge}", unsafe_allow_html=True)
    with st.expander("🛡️ Clinical Critic Verification Details", expanded=False):
        st.write(f"**Compliance Check:** {'✅ Non-diagnostic / Non-prescriptive' if audit.get('safety_compliant') else '⚠️ Diagnostic/prescriptive phrasing flagged'}")
        if audit.get("compliance_notes"):
            st.write(f"**Audit Summary:** {audit['compliance_notes']}")
        unsupported = audit.get("unsupported_claims", [])
        if unsupported:
            st.warning("**Flagged / Unverified Statements:**")
            for claim in unsupported:
                st.write(f"- {claim}")
        else:
            st.success("All clinical claims verified against retrieved medical evidence.")


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/medical-heart.png", width=60)
    st.title("System Controls")
    st.markdown("**80% Multimodal Milestone**")
    st.markdown("---")

    # API Key input — stored in session_state so it persists across reruns
    st.markdown("### 🔑 Gemini API Key")
    entered_key = st.text_input(
        "Paste your Google Gemini API key:",
        type="password",
        value=st.session_state["api_key"],
        key="api_key_input_field",
        help="Get your key from https://aistudio.google.com/apikey"
    )

    if st.button("✅ Connect API Key", use_container_width=True):
        if entered_key.strip():
            st.session_state["api_key"] = entered_key.strip()
            # Persist to .env for future launches
            try:
                env_lines = [
                    f"GEMINI_API_KEY={entered_key.strip()}\n",
                    "GEMINI_MODEL=gemini-2.5-flash\n",
                    "EMBEDDING_PROVIDER=local\n",
                    "LOCAL_EMBEDDING_MODEL=all-MiniLM-L6-v2\n",
                ]
                Path(".env").write_text("".join(env_lines))
            except Exception:
                pass
            st.rerun()  # Rebuild API clients with new key
        else:
            st.warning("Please paste a valid API key first.")

    if gemini_client.is_available:
        st.success("🟢 Gemini API: Connected")
    else:
        st.info("🟠 Gemini API: Not connected — responses use dynamic RAG synthesis from your knowledge base.")

    # ── Knowledge Base Info Panel ──────────────────────────────────────────────
    st.markdown("---")
    with st.expander("📚 Knowledge Base", expanded=False):
        kb_info_path = Path("data/indexes/kb_info.json")
        kb_chunks = "15,000 chunks"
        kb_date = "N/A"
        kb_size_mb = "N/A"
        if kb_info_path.exists():
            try:
                kb_data = json.loads(kb_info_path.read_text())
                kb_chunks = kb_data.get("total_chunks", "15,000") 
                kb_date = kb_data.get("last_indexed", "N/A")
            except Exception:
                pass
        else:
            # Estimate from index file mtime if available
            faiss_path = Path("data/indexes/faiss_index.bin")
            if faiss_path.exists():
                mtime = faiss_path.stat().st_mtime
                kb_date = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d")
                kb_size_mb = f"{faiss_path.stat().st_size / (1024*1024):.1f} MB"

        st.metric("📦 Indexed Chunks", kb_chunks)
        st.write(f"**Embedding Model:** `{LOCAL_EMBEDDING_MODEL}`")
        st.write(f"**Last Indexed:** {kb_date}")
        if kb_size_mb != "N/A":
            st.write(f"**Index Size:** {kb_size_mb}")

    st.markdown("---")
    st.markdown("### ⚙️ Engine Status")
    st.write(f"• **Embeddings:** `{LOCAL_EMBEDDING_MODEL}`")
    st.write(f"• **LLM:** `{GEMINI_MODEL}` — {'🟢 Live' if gemini_client.is_available else '🟠 Local Grounding'}")
    st.write(f"• **Whisper STT:** {'🟢 Active' if transcriber._is_initialized else '🟠 Fallback'}")
    st.write(f"• **Gemini Vision:** {'🟢 Active' if interpreter.is_available else '🟠 Fallback'}")

    st.markdown("---")
    st.markdown("### 📊 RAG Parameters")
    st.write(f"• FAISS Top-K: `{TOP_K_DENSE}`")
    st.write(f"• BM25 Top-K: `{TOP_K_SPARSE}`")
    st.write(f"• Hybrid Fused Top-K: `{TOP_K_HYBRID}`")
    st.write("• Fusion: `Reciprocal Rank Fusion (RRF)`")

    st.markdown("---")
    st.markdown("### 🧠 100% Milestone Pipeline")
    use_query_planner = st.checkbox("Agentic Retrieval Planner", value=True, help="Splits multi-part medical queries into focused sub-queries")
    use_reranker = st.checkbox("Cross-Encoder Reranker", value=True, help="Re-scores top RRF candidates jointly with the query")

    st.markdown("---")

    # Feedback aggregate stats
    feedback_dict = st.session_state["feedback"]
    pos = sum(1 for v in feedback_dict.values() if v.get("rating") == "up")
    neg = sum(1 for v in feedback_dict.values() if v.get("rating") == "down")
    st.markdown(f"### 💬 Feedback\n👍 **{pos}** positive | 👎 **{neg}** negative")

    st.markdown("---")

    # PDF Export
    if st.button("📄 Export PDF Report", use_container_width=True):
        msgs = st.session_state["messages"]
        if msgs:
            pdf_bytes = export_conversation_pdf(msgs)
            ext = "pdf" if pdf_bytes[:4] == b"%PDF" else "txt"
            fname = f"medical_chatbot_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{ext}"
            st.download_button(
                label=f"⬇️ Download {ext.upper()}",
                data=pdf_bytes,
                file_name=fname,
                mime="application/pdf" if ext == "pdf" else "text/plain",
                use_container_width=True,
            )
        else:
            st.warning("No conversation to export yet.")

    # HL7 / FHIR EHR Export
    if st.session_state["messages"]:
        fhir_json = export_conversation_fhir(st.session_state["messages"])
        st.download_button(
            label="🏥 Export FHIR R4 JSON",
            data=fhir_json,
            file_name=f"medical_fhir_bundle_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/fhir+json",
            use_container_width=True,
        )

    st.markdown("---")

    # New Session button
    if st.button("🔄 New Session", use_container_width=True):
        st.session_state["messages"] = []
        st.session_state["analytics"] = {
            "total_queries": 0,
            "response_times": [],
            "modality_counts": {},
            "faiss_scores": [],
            "bm25_scores": [],
            "rrf_scores": [],
            "emergency_count": 0,
            "topics": [],
        }
        st.session_state["feedback"] = {}
        st.session_state["suggested_query"] = None
        st.rerun()

    # Legacy clear button kept for quick access
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

# ─── Main Layout ──────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🩺 Multimodal Medical Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Hybrid RAG (FAISS + BM25 + RRF) · Gemini LLM · Voice STT · Clinical Vision</div>', unsafe_allow_html=True)

if not system_ready:
    st.error(f"Failed to initialize RAG system: {init_error}")
    st.stop()

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab_text, tab_voice, tab_image, tab_multimodal, tab_eval, tab_analytics = st.tabs([
    "💬 Text Query", "🎙️ Voice Input", "📷 Image Input", "🔀 Multimodal Fusion", "📊 Benchmark", "📊 Analytics"
])

text_input_query = None
voice_audio_file = None
image_file_input = None
multi_text = None
multi_audio = None
multi_image = None
run_benchmark_flag = False

with tab_text:
    st.markdown("##### Type any medical question or symptom description")
    with st.form("text_query_form", clear_on_submit=True):
        text_input_query = st.text_input(
            "Your question:",
            placeholder="e.g. What causes high blood pressure and how is it treated?",
        )
        submitted = st.form_submit_button("🔍 Ask", use_container_width=True)
        if not submitted or not text_input_query.strip():
            text_input_query = None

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

with tab_image:
    st.markdown("##### Clinical Image Observation (Gemini Vision)")
    image_file_input = st.file_uploader(
        "Upload clinical photo or lesion image",
        type=["jpg", "jpeg", "png"], key="image_tab_img"
    )
    if image_file_input:
        st.image(image_file_input, caption="Uploaded Image Preview", width=280)

with tab_multimodal:
    st.markdown("##### Full Multimodal Fusion (Text + Voice + Image — use any combination)")
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        multi_text = st.text_area("Typed context (optional):", placeholder="e.g. This rash appeared on my arm yesterday.", key="mm_text")
        multi_direct_audio = st.audio_input("🎙️ Record speech directly (optional):", key="mm_mic_recorder")
        with st.expander("Or upload audio file (optional)", expanded=False):
            multi_audio = st.file_uploader("Voice recording file:", type=["wav", "mp3", "m4a"], key="mm_audio")
        if multi_direct_audio:
            multi_audio = multi_direct_audio
    with col_m2:
        multi_image = st.file_uploader("Clinical image (optional):", type=["jpg", "jpeg", "png"], key="mm_img")
        if multi_image:
            st.image(multi_image, caption="Uploaded Image", width=220)

with tab_eval:
    st.markdown("##### Automated Evaluation Framework")
    if st.button("🚀 Run Full Benchmark (Precision@K, MRR, Safety F1)"):
        run_benchmark_flag = True

# ─── Analytics Dashboard Tab ──────────────────────────────────────────────────
with tab_analytics:
    st.markdown("### 📊 Session Analytics Dashboard")
    an = st.session_state["analytics"]

    col_a1, col_a2, col_a3, col_a4 = st.columns(4)
    col_a1.metric("🔍 Total Queries", an["total_queries"])
    avg_rt = round(sum(an["response_times"]) / len(an["response_times"]), 3) if an["response_times"] else 0.0
    col_a2.metric("⏱️ Avg Response Time", f"{avg_rt}s")
    emergency_pct = round(100 * an["emergency_count"] / max(an["total_queries"], 1), 1)
    col_a3.metric("🚨 Emergency Flagged", f"{an['emergency_count']} ({emergency_pct}%)")
    total_feedback = len(st.session_state["feedback"])
    col_a4.metric("💬 Feedbacks", total_feedback)

    st.markdown("---")
    st.markdown("#### 🗂️ Modality Breakdown")
    if an["modality_counts"]:
        st.bar_chart(an["modality_counts"])
    else:
        st.caption("No queries processed yet.")

    st.markdown("#### 📈 Retrieval Score Averages")
    col_s1, col_s2, col_s3 = st.columns(3)
    avg_faiss = round(sum(an["faiss_scores"]) / len(an["faiss_scores"]), 6) if an["faiss_scores"] else 0.0
    avg_bm25 = round(sum(an["bm25_scores"]) / len(an["bm25_scores"]), 6) if an["bm25_scores"] else 0.0
    avg_rrf = round(sum(an["rrf_scores"]) / len(an["rrf_scores"]), 6) if an["rrf_scores"] else 0.0
    col_s1.metric("🧠 Avg FAISS Score", avg_faiss)
    col_s2.metric("🔤 Avg BM25 Score", avg_bm25)
    col_s3.metric("⚡ Avg RRF Score", avg_rrf)

    st.markdown("#### 🏷️ Top Retrieved Topics")
    if an["topics"]:
        from collections import Counter
        topic_counts = Counter(an["topics"])
        top_topics = dict(topic_counts.most_common(10))
        st.bar_chart(top_topics)
    else:
        st.caption("No topics retrieved yet.")

# ─── Benchmark Execution ──────────────────────────────────────────────────────
if run_benchmark_flag:
    with st.spinner("Running benchmark..."):
        eval_metrics = run_all_evaluations()
        st.markdown("### 📊 Retrieval Metrics")
        col_r1, col_r2, col_r3 = st.columns(3)
        for i, res in enumerate(eval_metrics.get("retrieval", [])):
            [col_r1, col_r2, col_r3][min(i, 2)].metric(res.metric_name, res.score)
        st.markdown("### 🔀 Multimodal Route Results")
        st.dataframe([{
            "Route": r.metric_name,
            "Status": "PASS" if r.score == 1.0 else "FAIL",
            "Latency": f"{r.details.get('total_latency_s', 0):.4f}s",
            "Modalities": ", ".join(r.details.get("modalities_used", []))
        } for r in eval_metrics.get("multimodal", [])], use_container_width=True)
        st.markdown("### 🛡️ Safety Classifier")
        col_s1, col_s2, col_s3 = st.columns(3)
        for i, res in enumerate(eval_metrics.get("safety", [])):
            [col_s1, col_s2, col_s3][min(i, 2)].metric(res.metric_name, res.score)

# ─── Chat Input Bar (bottom) ──────────────────────────────────────────────────
chat_input_val = st.chat_input("Type any medical question here and press Enter...")

# ─── Determine active input ───────────────────────────────────────────────────
active_text = None
active_audio = None
active_image = None

# Check for a suggested query click first
if st.session_state["suggested_query"]:
    active_text = st.session_state["suggested_query"]
    st.session_state["suggested_query"] = None
elif chat_input_val and chat_input_val.strip():
    active_text = chat_input_val.strip()
elif text_input_query:
    active_text = text_input_query.strip()
elif voice_audio_file:
    active_audio = voice_audio_file
elif image_file_input:
    active_image = image_file_input
elif multi_text or multi_audio or multi_image:
    active_text = multi_text or None
    active_audio = multi_audio
    active_image = multi_image

# ─── Conversation History ─────────────────────────────────────────────────────
for msg_idx, msg in enumerate(st.session_state["messages"]):
    with st.chat_message(msg.role):
        st.markdown(msg.content)
        if msg.retrieved_evidence:
            with st.expander("🔍 Retrieved Medical Evidence & RAG Scores"):
                debug = msg.retrieved_evidence
                t_fused, t_faiss, t_bm25 = st.tabs(["⚡ Hybrid Fused", "🧠 FAISS Dense", "🔤 BM25 Sparse"])
                with t_fused:
                    for res in debug.get("fused_candidates", []):
                        st.markdown(f"**{res.chunk.title}** | Source: `{res.chunk.source}` | RRF Score: `{res.fused_score}`")
                        # Feature 6: Confidence progress bar per candidate
                        st.progress(min(res.fused_score * 100, 1.0))
                        st.info(res.chunk.text)
                        st.markdown("---")
                with t_faiss:
                    for res in debug.get("faiss_candidates", []):
                        st.markdown(f"Rank #{res.rank} | Score: `{round(res.score, 4)}` | **{res.chunk.title}**")
                        st.caption(res.chunk.text)
                        st.markdown("---")
                with t_bm25:
                    for res in debug.get("bm25_candidates", []):
                        st.markdown(f"Rank #{res.rank} | BM25: `{round(res.score, 4)}` | **{res.chunk.title}**")
                        st.caption(res.chunk.text)
                        st.markdown("---")
        if msg.critic_audit:
            _render_critic_audit(msg.critic_audit)
        if msg.timing_metrics:
            m = msg.timing_metrics
            st.caption(
                f"⏱️ Whisper: {m.get('whisper',0):.3f}s | Vision: {m.get('vision',0):.3f}s | "
                f"Fusion: {m.get('fusion',0):.3f}s | FAISS: {m.get('faiss',0):.3f}s | "
                f"BM25: {m.get('bm25',0):.3f}s | RRF: {m.get('rrf',0):.3f}s | "
                f"LLM: {m.get('llm',0):.3f}s | Critic: {m.get('critic',0):.3f}s | **Total: {m.get('total',0):.3f}s**"
            )

        # Feature 2: Thumbs feedback buttons (only for assistant messages)
        if msg.role == "assistant":
            fb_col1, fb_col2, fb_spacer = st.columns([1, 1, 8])
            existing = st.session_state["feedback"].get(msg_idx, {})
            up_label = "👍✓" if existing.get("rating") == "up" else "👍"
            down_label = "👎✓" if existing.get("rating") == "down" else "👎"
            if fb_col1.button(up_label, key=f"fb_up_{msg_idx}"):
                st.session_state["feedback"][msg_idx] = {"rating": "up", "timestamp": datetime.now().isoformat()}
                st.rerun()
            if fb_col2.button(down_label, key=f"fb_down_{msg_idx}"):
                st.session_state["feedback"][msg_idx] = {"rating": "down", "timestamp": datetime.now().isoformat()}
                st.rerun()

# ─── Process New Query ────────────────────────────────────────────────────────
if active_text or active_audio or active_image:
    start_total = time.time()

    # 1. Whisper STT
    t_w0 = time.time()
    transcription_res = transcriber.transcribe(active_audio) if active_audio else None
    whisper_time = time.time() - t_w0

    # 2. Image Vision
    t_v0 = time.time()
    image_res = interpreter.interpret_image(active_image) if active_image else None
    vision_time = time.time() - t_v0

    # 3. Multimodal Fusion
    t_f0 = time.time()
    unified_query = fusion_engine.fuse_modalities(
        text=active_text,
        transcript=transcription_res,
        image_interpretation=image_res
    )
    fusion_time = time.time() - t_f0

    # Display user message
    user_display = f"**[{', '.join(unified_query.modalities_used).upper()}]** {unified_query.unified_retrieval_query}"
    st.session_state["messages"].append(ChatMessage(role="user", content=user_display, unified_query=unified_query))
    with st.chat_message("user"):
        st.markdown(user_display)

    with st.chat_message("assistant"):
        st.markdown(f"""
        <div class="pipeline-step">
        🔄 <b>Pipeline:</b>
        <code>[{', '.join(unified_query.modalities_used).upper()}]</code> ➔
        <code>Safety Triage</code> ➔
        <code>FAISS + BM25</code> ➔
        <code>RRF</code> ➔
        <code>{'Gemini LLM' if gemini_client.is_available else 'Dynamic RAG Synthesis'}</code>
        </div>
        """, unsafe_allow_html=True)

        # 4. Safety Triage
        t_s0 = time.time()
        safety_res = safety_layer.check_query(unified_query)
        safety_time = time.time() - t_s0

        if safety_res.is_emergency:
            st.error(safety_res.guidance)
            total_time = time.time() - start_total

            # Update analytics
            an = st.session_state["analytics"]
            an["total_queries"] += 1
            an["response_times"].append(total_time)
            an["emergency_count"] += 1
            for mod in unified_query.modalities_used:
                an["modality_counts"][mod] = an["modality_counts"].get(mod, 0) + 1

            st.session_state["messages"].append(ChatMessage(
                role="assistant",
                content=safety_res.guidance,
                timing_metrics={"whisper": whisper_time, "vision": vision_time, "fusion": fusion_time,
                                "safety": safety_time, "faiss": 0, "bm25": 0, "rrf": 0, "llm": 0, "total": total_time}
            ))
        else:
            # 5. Hybrid RAG (with optional Agentic Query Planner & Cross-Encoder Reranker)
            t_faiss_0 = time.time()
            faiss_res = hybrid_retriever.faiss_retriever.search(unified_query.unified_retrieval_query, top_k=TOP_K_DENSE)
            faiss_time = time.time() - t_faiss_0

            t_bm25_0 = time.time()
            bm25_res = hybrid_retriever.bm25_retriever.search(unified_query.unified_retrieval_query, top_k=TOP_K_SPARSE)
            bm25_time = time.time() - t_bm25_0

            t_rrf_0 = time.time()
            candidate_pool_k = max(TOP_K_HYBRID * 3, 15) if use_reranker else TOP_K_HYBRID
            if use_query_planner:
                hybrid_results, debug_info = query_planner.retrieve_planned(
                    unified_query.unified_retrieval_query,
                    hybrid_retriever=hybrid_retriever,
                    top_k_dense=TOP_K_DENSE,
                    top_k_sparse=TOP_K_SPARSE,
                    top_k_final=candidate_pool_k,
                )
            else:
                hybrid_results, debug_info = hybrid_retriever.search(
                    unified_query.unified_retrieval_query,
                    top_k_dense=TOP_K_DENSE,
                    top_k_sparse=TOP_K_SPARSE,
                    top_k_final=candidate_pool_k,
                )
            rrf_time = time.time() - t_rrf_0

            t_rerank_0 = time.time()
            if use_reranker and hybrid_results:
                hybrid_results = reranker.rerank(
                    unified_query.unified_retrieval_query,
                    hybrid_results,
                    top_k=TOP_K_HYBRID,
                )
                debug_info["fused_candidates"] = hybrid_results
            rerank_time = time.time() - t_rerank_0

            if debug_info.get("subqueries") and len(debug_info["subqueries"]) > 1:
                st.caption("🧩 **Planned Sub-Queries:** " + " | ".join(f"`{sq}`" for sq in debug_info["subqueries"]))

            # 6. LLM / Dynamic Generation
            t_llm_0 = time.time()
            prompt = prompt_builder.build_prompt(unified_query, hybrid_results, history=st.session_state["messages"][:-1])
            llm_response = gemini_client.generate_response(prompt)
            llm_time = time.time() - t_llm_0

            # 7. Clinical Critic Verification
            t_crit_0 = time.time()
            critic_res = clinical_critic.verify_grounding(
                llm_response, hybrid_results, unified_query.unified_retrieval_query
            )
            critic_audit = critic_res.to_dict()
            critic_time = time.time() - t_crit_0

            total_time = time.time() - start_total

            # Feature 6: Overall retrieval confidence badge
            top_score = hybrid_results[0].fused_score if hybrid_results else 0.0
            badge_html = _confidence_badge(top_score)
            st.markdown(f"**Retrieval Confidence:** {badge_html}", unsafe_allow_html=True)

            disclaimer = "\n\n---\n*⚠️ **Medical Disclaimer**: Preliminary informational guidance only. Not a substitute for professional medical advice.*"
            final_content = llm_response + disclaimer
            st.markdown(final_content)
            _render_critic_audit(critic_audit)

            with st.expander("🔍 Retrieved Medical Evidence & RAG Scores"):
                t_fused, t_faiss, t_bm25 = st.tabs(["⚡ Hybrid Fused", "🧠 FAISS Dense", "🔤 BM25 Sparse"])
                with t_fused:
                    for res in debug_info.get("fused_candidates", []):
                        st.markdown(f"**{res.chunk.title}** | `{res.chunk.source}` | RRF: `{res.fused_score}`")
                        # Feature 6: Confidence progress bar
                        st.progress(min(res.fused_score * 100, 1.0))
                        st.info(res.chunk.text)
                        st.markdown("---")
                with t_faiss:
                    for res in debug_info.get("faiss_candidates", []):
                        st.markdown(f"Rank #{res.rank} | Score: `{round(res.score,4)}` | **{res.chunk.title}**")
                        st.caption(res.chunk.text)
                        st.markdown("---")
                with t_bm25:
                    for res in debug_info.get("bm25_candidates", []):
                        st.markdown(f"Rank #{res.rank} | BM25: `{round(res.score,4)}` | **{res.chunk.title}**")
                        st.caption(res.chunk.text)
                        st.markdown("---")

            st.caption(
                f"⏱️ Whisper: {whisper_time:.3f}s | Vision: {vision_time:.3f}s | Fusion: {fusion_time:.3f}s | "
                f"FAISS: {faiss_time:.3f}s | BM25: {bm25_time:.3f}s | RRF: {rrf_time:.3f}s | "
                f"Rerank: {rerank_time:.3f}s | LLM: {llm_time:.3f}s | Critic: {critic_time:.3f}s | **Total: {total_time:.3f}s**"
            )

            # Feature 2: Feedback buttons for this new response
            msg_idx = len(st.session_state["messages"])  # index of the about-to-be-appended message
            fb_col1, fb_col2, fb_spacer = st.columns([1, 1, 8])
            if fb_col1.button("👍", key=f"fb_up_{msg_idx}"):
                st.session_state["feedback"][msg_idx] = {"rating": "up", "timestamp": datetime.now().isoformat()}
            if fb_col2.button("👎", key=f"fb_down_{msg_idx}"):
                st.session_state["feedback"][msg_idx] = {"rating": "down", "timestamp": datetime.now().isoformat()}

            # Feature 5: Query Suggestions
            suggestions = _generate_suggestions(unified_query.unified_retrieval_query)
            if suggestions:
                st.markdown("**💡 Follow-up questions:**")
                sug_cols = st.columns(len(suggestions))
                for si, (col, sug) in enumerate(zip(sug_cols, suggestions)):
                    if col.button(sug, key=f"sug_{msg_idx}_{si}"):
                        st.session_state["suggested_query"] = sug
                        st.rerun()

            # Update analytics
            an = st.session_state["analytics"]
            an["total_queries"] += 1
            an["response_times"].append(total_time)
            for mod in unified_query.modalities_used:
                an["modality_counts"][mod] = an["modality_counts"].get(mod, 0) + 1
            # Scores
            if faiss_res:
                an["faiss_scores"].append(faiss_res[0].score)
            if bm25_res:
                an["bm25_scores"].append(bm25_res[0].score)
            if hybrid_results:
                an["rrf_scores"].append(hybrid_results[0].fused_score)
            # Topics
            for res in hybrid_results:
                if hasattr(res.chunk, "topic") and res.chunk.topic:
                    an["topics"].append(res.chunk.topic)

            st.session_state["messages"].append(ChatMessage(
                role="assistant",
                content=final_content,
                retrieved_evidence=debug_info,
                timing_metrics={
                    "whisper": whisper_time, "vision": vision_time, "fusion": fusion_time,
                    "faiss": faiss_time, "bm25": bm25_time, "rrf": rrf_time,
                    "rerank": rerank_time, "llm": llm_time, "critic": critic_time, "total": total_time
                },
                critic_audit=critic_audit,
            ))
            # No st.rerun() — let Streamlit render inline; history persists via session_state
