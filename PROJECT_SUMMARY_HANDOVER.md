# Project Handover & Technical Specification Document

**Project Title**: Enhanced Multimodal Medical Chatbot: An Agentic and Hybrid RAG Approach for Accessible Healthcare  
**Scope Delivered**: Foundational Core Engine (~20% Architecture: Text-based Hybrid RAG + Grounded Gemini LLM + Streamlit UI + Safety Triage)  
**Status**: 100% Implemented, Verified, and Tested (8/8 Unit Tests Passing)  

---

## 1. Project Context & Vision

This repository contains the foundational core engine for the B.Tech Computer Science Engineering project:  
**"Enhanced Multimodal Medical Chatbot: An Agentic and Hybrid RAG Approach for Accessible Healthcare"**.

The application is designed with a **future-ready, modular architecture**. The current core engine establishes the text-based Hybrid RAG pipeline (FAISS + BM25), medical safety triage, prompt grounding, Gemini LLM generation, and a Streamlit UI with a live RAG evidence inspector. Future milestones (Image Processing, Whisper Voice, Agentic Triage/Retrieval/Safety Agents, Cross-Encoder Reranking) will build **directly on top** of this codebase using pre-constructed interface stubs.

---

## 2. Directory Structure & File Inventory

```
medical_chatbot/
├── app.py                      # Main Streamlit UI with RAG Evidence Inspector & Latency Metrics
├── config/
│   └── settings.py             # App configurations, RAG hyperparameters, file paths
├── data/
│   ├── raw/                    # Raw medical documents (sample_medical_kb.json)
│   ├── processed/              # Cleaned & paragraph-chunked JSON dataset (medical_chunks.json)
│   └── indexes/                # Serialized FAISS bin, chunk metadata pkl, and BM25 pkl files
├── ingestion/
│   ├── loader.py               # Raw document JSON & directory loader
│   ├── cleaner.py              # Text cleaning & whitespace normalizer
│   └── chunker.py              # Paragraph-aware chunking engine preserving metadata
├── embeddings/
│   └── embedder.py             # Modular embedder (SentenceTransformers all-MiniLM-L6-v2 / Google AI)
├── retrieval/
│   ├── faiss_retriever.py      # FAISS dense vector retriever (384-dimensional L2)
│   ├── bm25_retriever.py       # BM25Okapi sparse keyword retriever
│   └── hybrid_retriever.py     # Hybrid RRF candidate fusion engine
├── generation/
│   ├── prompt_builder.py       # Context-grounded system prompt builder
│   └── gemini_client.py        # Gemini API client (gemini-2.5-flash with offline mock fallback)
├── safety/
│   └── safety_layer.py         # Pre-retrieval medical emergency triage filter
├── models/
│   └── schemas.py              # Pydantic & DataClass schemas (Document, Chunk, SafetyResult, etc.)
├── future_modules/
│   └── interfaces.py           # Interface stubs for Vision, Voice, Agents, and Reranking
├── utils/
│   ├── logging.py              # Privacy-safe structured logging
│   └── text_utils.py           # Medical term tokenizer
├── scripts/
│   ├── ingest.py               # CLI document ingestion script
│   └── build_indexes.py        # CLI index building and serialization script
├── tests/
│   ├── test_cleaner.py
│   ├── test_chunker.py
│   ├── test_bm25.py
│   ├── test_faiss.py
│   ├── test_hybrid.py
│   ├── test_prompt.py
│   └── test_safety.py
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── PROJECT_SUMMARY_HANDOVER.md
```

---

## 3. Module Breakdown & Technical Implementation Details

### A. Configuration (`config/settings.py`)
- Reads `.env` via `python-dotenv`.
- Hyperparameters:
  - `CHUNK_SIZE = 500`
  - `CHUNK_OVERLAP = 50`
  - `TOP_K_DENSE = 5`
  - `TOP_K_SPARSE = 5`
  - `TOP_K_HYBRID = 3`
  - `RRF_K = 60`
  - `RRF_ALPHA = 0.5`
  - `LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"` (384 dimensions)
  - `GEMINI_MODEL = "gemini-2.5-flash"`

### B. Data Schemas (`models/schemas.py`)
- `Document`: Raw document containing `id`, `title`, `content`, `source`, `topic`, `metadata`.
- `Chunk`: Metadata-preserved paragraph chunk containing `chunk_id`, `doc_id`, `title`, `topic`, `source`, `text`, `char_count`, `word_count`.
- `RetrievalResult`: Candidate result from FAISS/BM25 with `chunk`, `score`, `retrieval_type`, `rank`.
- `HybridSearchResult`: Fused candidate with `chunk`, `fused_score`, `faiss_rank`, `faiss_score`, `bm25_rank`, `bm25_score`.
- `SafetyResult`: Triage output containing `is_emergency`, `risk_level`, `category`, `guidance`.
- `ChatMessage`: Session message object for Streamlit session history.

### C. Ingestion Pipeline (`ingestion/`)
- `loader.py`: Parses JSON document arrays.
- `cleaner.py`: Removes control characters, normalizes carriage returns, and strips excessive spaces.
- `chunker.py`: Paragraph-aware chunker splitting by `\n\n`. If a paragraph exceeds `CHUNK_SIZE`, it sub-splits along sentence boundaries while retaining all document and source metadata.

### D. Embedding Layer (`embeddings/embedder.py`)
- Modular embedding wrapper. Uses local `SentenceTransformer("all-MiniLM-L6-v2")` producing 384-dimensional dense vectors. Supports switching to `EMBEDDING_PROVIDER=google` (`text-embedding-004`) when API key is provided.

### E. Retrieval Engine (`retrieval/`)
- **FAISS Dense Search (`faiss_retriever.py`)**: Builds an L2 vector index (`faiss.IndexFlatL2`). Converts L2 distance to normalized similarity:
  \[
  similarity = \frac{1}{1 + distance}
  \]
- **BM25 Sparse Search (`bm25_retriever.py`)**: Tokenizes medical terms preserving hyphenated drugs/symptoms using `tokenize_medical_text` and indexes with `rank_bm25.BM25Okapi`.
- **Hybrid RRF Fusion (`hybrid_retriever.py`)**: Combines dense and sparse rankings using Reciprocal Rank Fusion:
  \[
  RRF\_Score(d) = \frac{\alpha}{k + rank_{dense}(d)} + \frac{1 - \alpha}{k + rank_{sparse}(d)}
  \]
  Returns both top fused chunks and raw candidate debug dictionaries.

### F. Medical Safety Layer (`safety/safety_layer.py`)
- Pre-retrieval triage module filtering high-risk red flags:
  - **Cardiac Emergency**: Crushing chest pain, radiation to left arm/jaw.
  - **Respiratory Distress**: Severe shortness of breath, blue lips, gasping.
  - **Stroke Signs**: Facial drooping, arm weakness, slurred speech (FAST).
  - **Mental Health Crisis**: Self-harm, suicide keywords (routes to 988 lifeline).
- Triggers immediate emergency UI warning, overriding informational RAG pipeline.

### G. Prompt Construction & Gemini Generation (`generation/`)
- `prompt_builder.py`: Formats retrieved context blocks, conversation history, and system directives preventing hallucination, prohibiting clinical diagnosis/prescribing, and requiring markdown headings.
- `gemini_client.py`: Calls Google Gemini API (`gemini-2.5-flash`). If `GEMINI_API_KEY` is not configured or offline, falls back to a structured mock response so the UI never crashes.

### H. Streamlit Application (`app.py`)
- Interactive UI with custom blue academic CSS theme.
- Sidebar displaying active model specs, embedding type, and RAG hyperparameters.
- Quick preset buttons for demo queries.
- Expandable **"Retrieved Medical Evidence"** inspector with 3 tabs:
  1. ⚡ **Hybrid Fused** (RRF Score, FAISS Rank, BM25 Rank, Source)
  2. 🧠 **FAISS Dense** (Similarity Score, Rank, Source)
  3. 🔤 **BM25 Sparse** (BM25 Score, Rank, Source)
- **Latency Breakdown**: Measures and displays Preprocessing, FAISS, BM25, Fusion, LLM, and Total Latency in seconds.

### I. Future Module Interfaces (`future_modules/interfaces.py`)
Provides abstract base classes for planned milestones:
- `ImageProcessingModule`: Medical image diagnosis stub.
- `VoiceTranscriptionModule`: Whisper audio transcription stub.
- `TriageAgentInterface`: Agentic triage orchestrator stub.
- `RetrievalAgentInterface`: Multi-query retrieval planner stub.
- `SafetyComplianceAgentInterface`: Safety auditor stub.
- `CrossEncoderRerankerInterface`: Deep learning reranker stub.
- `MultimodalQueryFusionInterface`: Multimodal fusion stub.

---

## 4. Execution & Testing Verification

### Commands
```bash
# 1. Run document ingestion
python scripts/ingest.py

# 2. Build FAISS and BM25 indexes
python scripts/build_indexes.py

# 3. Run automated test suite
python -m pytest tests/

# 4. Start Streamlit web app
streamlit run app.py
```

### Test Suite Results
```
tests\test_bm25.py .                                                     [ 12%]
tests\test_chunker.py .                                                  [ 25%]
tests\test_cleaner.py ..                                                 [ 50%]
tests\test_faiss.py .                                                    [ 62%]
tests\test_hybrid.py .                                                   [ 75%]
tests\test_prompt.py .                                                   [ 87%]
tests\test_safety.py .                                                   [100%]

============================= 8 passed in 38.18s ==============================
```

---

## 5. Guide for Future LLM Conversations & Extensions

When sharing this project with another LLM or continuing development in future turns:

1. **Context Prompt for LLM**:
   > *"We are building the B.Tech CSE project titled 'Enhanced Multimodal Medical Chatbot: An Agentic and Hybrid RAG Approach for Accessible Healthcare'. The text-based Hybrid RAG core engine (FAISS + BM25 + RRF + Gemini LLM + Streamlit UI + Safety Triage) is fully built and tested in `app.py`, `retrieval/`, `ingestion/`, `embeddings/`, and `generation/`. We are now extending the codebase by implementing [Feature Name] using the interface in `future_modules/interfaces.py`."*

2. **Extending Features**:
   - To add **Image Processing**: Implement `future_modules/interfaces.py::ImageProcessingModule` and integrate into `app.py`.
   - To add **Voice Input**: Implement `future_modules/interfaces.py::VoiceTranscriptionModule` with `openai-whisper` and add an `st.audio_input` widget to `app.py`.
   - To add **Agentic Orchestration**: Implement `TriageAgentInterface` / `RetrievalAgent` using LangGraph / AutoGen without touching the existing `retrieval/hybrid_retriever.py` core logic.
