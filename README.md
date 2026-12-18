# Enhanced Multimodal Medical Chatbot: An Agentic and Hybrid RAG Approach for Accessible Healthcare

> **Milestone**: 50% Multimodal Milestone  
> **Degree**: B.Tech Computer Science Engineering  

---

## 1. Project Vision & Multimodal Architecture

The overarching goal of this project is to build an agentic, multimodal, hybrid RAG medical chatbot for accessible healthcare. For the **50% Milestone**, we have fully integrated **Voice (OpenAI Whisper)**, **Vision (Gemini Vision)**, **Multimodal Query Fusion**, **Multimodal Safety Triage**, and an **Automated Evaluation Framework**, delivering a fully functional, demonstrable, and academically defensible prototype.

### System Architecture Diagram (50% Milestone Prototype)

```
                       ┌─────────────────────────────────────────────────┐
                       │     Streamlit Multimodal User Interface         │
                       │   [ Text Query | Voice STT | Clinical Image ]   │
                       └────────────────────────┬────────────────────────┘
                                                │
                                                ▼
                       ┌─────────────────────────────────────────────────┐
                       │   Multimodal Input Normalization & STT/Vision   │
                       │  (OpenAI Whisper STT + Gemini Vision Extractor) │
                       └────────────────────────┬────────────────────────┘
                                                │
                                                ▼
                       ┌─────────────────────────────────────────────────┐
                       │        Multimodal Query Fusion Engine           │
                       │    (Fuses Text + Transcript + Observations)     │
                       └────────────────────────┬────────────────────────┘
                                                │
                                                ▼
                       ┌─────────────────────────────────────────────────┐
                       │   Multimodal Medical Safety Triage Check        │
                       └────────────────────────┬────────────────────────┘
                                                │ (Safe UnifiedQuery)
                                                ▼
                     ┌──────────────────────────┴──────────────────────────┐
                     │                                                     │
                     ▼                                                     ▼
        ┌─────────────────────────┐                           ┌─────────────────────────┐
        │   FAISS Dense Search    │                           │   BM25 Sparse Search    │
        │  Semantic Vector Index  │                           │  Medical Keyword Index  │
        └────────────┬────────────┘                           └────────────┬────────────┘
                     │                                                     │
                     └──────────────────────────┬──────────────────────────┘
                                                │
                                                ▼
                       ┌─────────────────────────────────────────────────┐
                       │         Reciprocal Rank Fusion (RRF)            │
                       └────────────────────────┬────────────────────────┘
                                                │
                                                ▼
                       ┌─────────────────────────────────────────────────┐
                       │      Context-Grounded Prompt Builder            │
                       └────────────────────────┬────────────────────────┘
                                                │
                                                ▼
                       ┌─────────────────────────────────────────────────┐
                       │         Google Gemini LLM Engine                │
                       └────────────────────────┬────────────────────────┘
                                                │
                                                ▼
                       ┌─────────────────────────────────────────────────┐
                       │   Streamlit Presentation & Inspector            │
                       │   + RAG Evidence Inspector & Latency Table      │
                       │   + Evaluation Benchmark Dashboard              │
                       └─────────────────────────────────────────────────┘
```

---

## 2. Academic Integrity & Status Classification

To maintain high standards of academic transparency, all features in this codebase are clearly classified as follows:

| Classification | Description | Status in 50% Milestone Prototype |
| :--- | :--- | :--- |
| **Base Paper Reference** | 1,613 WebMD pages / 27,744 chunks reference benchmark | Benchmark target for future full dataset scale |
| **Proposed Enhancement** | Hybrid RAG (FAISS + BM25) with Reciprocal Rank Fusion | **Implemented & Active** |
| **Implemented (50%)** | Text, Speech-to-Text (Whisper), Image Interpretation (Gemini Vision), Multimodal Fusion, Multimodal Safety Triage, 6 Modality Routes, Benchmark Evaluation Suite | **Implemented & Fully Verified** |
| **Planned (Future 100%)** | Agentic Orchestrator Routing, Cross-Encoder Reranker, Full Dataset Scale Expansion | **Planned for Final Milestone** |

---

## 3. Technology Stack

- **Language**: Python 3.10+
- **Frontend / UI**: Streamlit 1.30+
- **Speech-to-Text (Voice)**: OpenAI Whisper (`base` model)
- **Vision (Clinical Image)**: Google Gemini Vision (`gemini-2.5-flash`)
- **Vector Retrieval (Dense)**: FAISS (`faiss-cpu`)
- **Lexical Retrieval (Sparse)**: BM25 (`rank-bm25`)
- **Embeddings**: Local HuggingFace `sentence-transformers` (`all-MiniLM-L6-v2`)
- **LLM**: Google Gemini API (`gemini-2.5-flash`) with structured offline fallback
- **Evaluation**: Custom evaluation suite tracking Precision@K, Recall@K, MRR, Route Latencies, Safety F1
- **Testing**: `pytest`

---

## 4. Directory Structure

```
medical_chatbot/
├── app.py                      # Main Streamlit application with live RAG inspector & benchmark dashboard
├── ARCHITECTURE.md             # Detailed 50% milestone system specs & multimodal route design
├── config/
│   └── settings.py             # Configuration parameters & environment paths
├── data/
│   ├── raw/                    # Raw medical knowledge base (WebMD-style articles)
│   ├── processed/              # Cleaned & paragraph-chunked JSON dataset
│   └── indexes/                # Serialized FAISS vector index & BM25 index files
├── ingestion/
│   ├── loader.py               # Raw document loader & metadata parser
│   ├── cleaner.py              # Text cleaning & whitespace normalization
│   └── chunker.py              # Paragraph-aware chunker preserving metadata
├── embeddings/
│   └── embedder.py             # Modular embedder (Local HuggingFace / Google AI)
├── voice/
│   └── transcriber.py          # OpenAI Whisper speech-to-text transcriber
├── image/
│   └── interpreter.py          # Gemini Vision clinical image interpreter
├── fusion/
│   └── query_fusion.py         # Multimodal Query Fusion engine
├── retrieval/
│   ├── faiss_retriever.py      # FAISS dense semantic retriever
│   ├── bm25_retriever.py       # BM25 sparse keyword retriever
│   └── hybrid_retriever.py     # Hybrid RRF fusion retriever
├── generation/
│   ├── prompt_builder.py       # Context-grounded prompt builder
│   └── gemini_client.py        # Gemini API client wrapper (with offline mock fallback)
├── safety/
│   └── safety_layer.py         # Medical triage & high-risk emergency filter across modalities
├── evaluation/                 # Benchmark evaluation framework
│   ├── retrieval_eval.py       # Precision@K, Recall@K, MRR metrics
│   ├── multimodal_eval.py      # 6 Modality route runner & latencies
│   ├── safety_eval.py          # Safety classifier accuracy/precision/recall/F1
│   └── benchmark_runner.py     # CLI & UI benchmark runner
├── models/
│   └── schemas.py              # Data models (Document, Chunk, UnifiedQuery, TranscriptionResult, ImageInterpretation)
├── utils/
│   ├── logging.py              # Privacy-safe structured logging
│   └── text_utils.py           # Medical term tokenizer
├── scripts/
│   ├── ingest.py               # CLI document ingestion script
│   └── build_indexes.py        # CLI index building script
├── tests/                      # Pytest automated test suite (16 test cases)
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 5. Technical Design: Hybrid RAG & Multimodal Fusion

Sparse keyword retrieval (BM25) and dense semantic retrieval (FAISS) complement each other's weaknesses:
- **FAISS** excels at understanding semantic intent and broad symptoms (e.g., mapping "feeling hot and shivering" to "fever").
- **BM25** excels at exact keyword matching for specific medical terminology, drug names, and conditions (e.g., "metformin", "pharyngitis").

### Reciprocal Rank Fusion (RRF) Formula
Candidates from FAISS and BM25 are fused using:
\[
RRF\_Score(d) = \frac{\alpha}{k + rank_{dense}(d)} + \frac{1 - \alpha}{k + rank_{sparse}(d)}
\]
where \(k = 60\) and \(\alpha = 0.5\).

---

## 6. Installation & Setup Guide

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Configure Environment Variables (Optional)
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Add your Gemini API key (Optional. If omitted, the app operates seamlessly in offline mock mode):
```env
GEMINI_API_KEY=your_google_gemini_api_key
```

### Step 3: Run Ingestion & Build Indexes
```bash
python scripts/ingest.py
python scripts/build_indexes.py
```

### Step 4: Run Automated Tests
```bash
pytest tests/
```

### Step 5: Start Streamlit Application
```bash
streamlit run app.py
```

---

## 7. 50% Milestone Presentation Script (For Faculty Review)

Follow this step-by-step presentation script during your evaluation:

1. **Introduction**:
   > *"Respected faculty, today I am presenting the 50% Milestone for 'Enhanced Multimodal Medical Chatbot: An Agentic and Hybrid RAG Approach for Accessible Healthcare'. In this milestone, we have fully integrated Voice Speech-to-Text using OpenAI Whisper, Clinical Image Analysis via Gemini Vision, Multimodal Query Fusion across 6 modality routes, Multimodal Safety Triage, and an Automated Evaluation Framework."*

2. **Step 1: Multimodal Inputs & 4 Workspace Tabs**:
   - Open `app.py`. Show the 5 workspace tabs: `💬 Text Query`, `🎙️ Voice Input`, `📷 Image Input`, `🔀 Multimodal Fusion`, `📊 Benchmark Dashboard`.

3. **Step 2: Voice Speech-to-Text & Clinical Vision Demo**:
   - Demonstrate uploading an audio recording or image, showing the extracted visual observations and clinical retrieval keywords.

4. **Step 3: Visual Processing Pipeline Tracker**:
   - Show the step-by-step processing tracker card:  
     `Modalities [TEXT, VOICE, IMAGE] ➔ Query Normalization ➔ Safety Triage ➔ FAISS + BM25 Search ➔ RRF Fusion ➔ Gemini Grounding`

5. **Step 4: Demonstrate Hybrid RAG Evidence Inspector**:
   - Open **"🔍 View Retrieved Medical Evidence & RAG Scores"**. Compare FAISS vector similarity, BM25 keyword scores, and Hybrid RRF fused rankings.

6. **Step 5: Benchmark Evaluation Dashboard**:
   - Switch to tab `📊 Benchmark Dashboard` and click **"🚀 Run Full System Evaluation Benchmark"**.
   - Show the live metrics for Retrieval (Precision@K, MRR), Multimodal Route Latencies, and Safety Classifier F1 score.

---

## 8. Safety & Ethical Limitations

- **Non-Diagnostic**: The vision and text models strictly avoid definitive medical diagnoses and focus on preliminary visual observations and clinical information retrieval.
- **Privacy First**: Audio files and image streams are processed ephemerally in memory and temporary files, keeping patient data private.
- **Rule-Based Emergency Filter**: High-risk cardiac, breathing, stroke, and trauma red flags trigger immediate emergency warnings.


---

## 80% Milestone Features

This section documents the features added in the **80% Milestone** build:

| # | Feature | Description |
|---|---------|-------------|
| 1 | **Multi-turn Conversation Memory (Sliding Window)** | `generation/prompt_builder.py` updated to include last **6 turns** of conversation history (up from 4), formatted as `USER/ASSISTANT` turns, capped at **3,000 characters** to prevent prompt overflow. |
| 2 | **User Feedback & Rating System** | After each assistant response, 👍/👎 buttons allow users to rate answers. Ratings are stored in `st.session_state["feedback"]` keyed by message index with timestamps. Aggregate stats shown in sidebar. |
| 3 | **PDF Report Export** | `utils/report_exporter.py` new module with `export_conversation_pdf()` using `fpdf2`. Generates a clean PDF with title, date, messages (truncated to 1500 chars), and a disclaimer footer. Falls back to plain-text if fpdf2 is unavailable. "📄 Export PDF Report" button in sidebar triggers `st.download_button`. |
| 4 | **Analytics Dashboard Tab** | New `📊 Analytics` tab showing: total queries, avg response time, modality breakdown (bar chart), retrieval score averages (FAISS/BM25/RRF), emergency flag rate, and top retrieved topics. All stats tracked in `st.session_state["analytics"]`. |
| 5 | **Query Suggestions** | After each response, 3 related follow-up questions are generated via a lightweight Gemini prompt and displayed as clickable pill buttons. Clicking a suggestion sets `st.session_state["suggested_query"]` and triggers re-processing. |
| 6 | **Confidence Score Display** | Each fused candidate in the evidence expander shows a `st.progress` bar proportional to its RRF score. An overall retrieval confidence badge (🟢 High / 🟡 Medium / 🔴 Low) is displayed above each response, based on the top fused score threshold. |
| 7 | **Conversation Clear & New Session Button** | "🔄 New Session" button in sidebar clears `messages`, `analytics`, `feedback`, and `suggested_query` from session state, then calls `st.rerun()`. The legacy "🗑️ Clear Conversation" button is retained. |
| 8 | **Knowledge Base Info Panel** | Collapsible "📚 Knowledge Base" section in sidebar displays total indexed chunks (from `data/indexes/kb_info.json` or falls back to FAISS index mtime/size), embedding model name, last indexed date, and index size via `st.metric`. |

---

## 100% Milestone Features

This section documents the final **100% Milestone** additions (see [PROJECT_100_PERCENT_SUMMARY.md](PROJECT_100_PERCENT_SUMMARY.md) for the complete architectural & benchmark overview):

| # | Feature | Description |
|---|---------|-------------|
| 1 | **Full MedQuAD Corpus Scaling (216K)** | `scripts/build_full_indexes.py` resumable, checkpointed indexer scaled FAISS and BM25 indexes from 15,000 to all **216,102** medical QA chunks. |
| 2 | **Clinical Critic Agent** | `safety/clinical_critic.py` (`ClinicalCriticAgent`) audits generated answers against retrieved evidence and checks non-diagnostic/non-prescriptive compliance, displaying a verification badge in `app.py`. |
| 3 | **Cross-Encoder Reranker** | `retrieval/reranker.py` (`CrossEncoderReranker`) re-scores top RRF candidates jointly with the user query using `cross-encoder/ms-marco-MiniLM-L-6-v2` (with sidebar toggle). |
| 4 | **Agentic Retrieval Planner** | `retrieval/query_planner.py` (`AgenticRetrievalPlanner`) decomposes compound multi-part queries into focused sub-queries and merges deduplicated Hybrid RAG results. |
| 5 | **HL7 / FHIR R4 EHR Export** | `utils/report_exporter.py` (`export_conversation_fhir`) exports consultation sessions as HL7 FHIR R4 `Bundle` (`DiagnosticReport` + `Communication`) JSON via the sidebar. |
| 6 | **Docker Containerization** | Added `Dockerfile` (`python:3.11-slim` + `ffmpeg`), `docker-compose.yml`, and `.dockerignore` for one-command deployment (`docker compose up --build`). |

