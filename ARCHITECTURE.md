# System Architecture & Technical Specifications: 50% Multimodal Milestone

## 1. Executive Summary

This document details the architectural design, multimodal routing specifications, safety mechanisms, and evaluation methodology of the **Enhanced Multimodal Medical Chatbot (50% Milestone)**. 

The system integrates **Text**, **Voice (OpenAI Whisper)**, and **Clinical Image Analysis (Gemini Vision)** into a unified retrieval-augmented generation engine supported by **FAISS dense vector search**, **BM25 sparse keyword search**, **Reciprocal Rank Fusion (RRF)**, and **Google Gemini LLM response grounding**.

---

## 2. End-to-End System Architecture Pipeline

```
+-------------------------------------------------------------------------------------------------+
|                                     INPUT MODALITIES                                            |
|   [ Direct Text Query ]         [ Audio Stream / WAV ]          [ Clinical Image / Photo ]       |
+----------------─┬────────────────────────┬────────────────────────────────┬────────────────-----+
                  │                        │                                │
                  ▼                        ▼                                ▼
       +───────────────────+    +─────────────────────+          +─────────────────────+
       | Text Normalizer   |    | Whisper Transcriber |          |  Gemini Vision AI   |
       | & Token Cleaner   |    | (OpenAI Whisper STT)|          | Observation Engine  |
       +──────────┬────────+    +──────────┬──────────+          +──────────┬──────────+
                  │                        │                                │
                  │ Raw Text               │ Transcript Text                │ Visual Features &
                  │                        │                                │ Clinical Keywords
                  └────────────────────────┴────────────────────────────────┘
                                           │
                                           ▼
                       +───────────────────────────────────────+
                       |    Multimodal Query Fusion Engine     |
                       | (Normalizes, Cleans & Fuses Features) |
                       +───────────────────┬───────────────────+
                                           │
                                           ▼
                                    [ UnifiedQuery ]
                                           │
                                           ▼
                       +───────────────────────────────────────+
                       |     Medical Safety Triage Check       |
                       | (Red-Flag Emergency Filter Heuristics)|
                       +───────────────────┬───────────────────+
                                           │
                         ┌─────────────────┴─────────────────┐
            Emergency?   │ YES                               │ NO (Safe Query)
                         ▼                                   ▼
             +───────────────────────+           +───────────────────────────+
             | Immediate Medical     |           | Dual Hybrid RAG Retrieval |
             | Emergency Red-Flag    |           |   (FAISS Dense Vector +   |
             | Warning Response      |           |   BM25 Sparse Lexical)    |
             +───────────────────────+           +─────────────┬─────────────+
                                                               │
                                                               ▼
                                                 +───────────────────────────+
                                                 | Reciprocal Rank Fusion    |
                                                 |  Candidate Score Merger   |
                                                 +─────────────┬─────────────+
                                                               │
                                                               ▼
                                                 +───────────────────────────+
                                                 | Context-Grounded Prompt   |
                                                 | Builder Engine            |
                                                 +─────────────┬─────────────+
                                                               │
                                                               ▼
                                                 +───────────────────────────+
                                                 | Google Gemini 2.5 LLM     |
                                                 | (Context-Grounded Response|
                                                 +─────────────┬─────────────+
                                                               │
                                                               ▼
                                                 +───────────────────────────+
                                                 | Streamlit Presentation UI |
                                                 | + RAG Evidence Inspector  |
                                                 | + Latency Metrics Table   |
                                                 +───────────────────────────+
```

---

## 3. Multimodal Modality Routes (All 6 Modalities Supported)

The system seamlessly supports 6 unique input combinations:

| Route ID | Input Combination | Processing Pipeline | Retrieval Query Generation |
| :--- | :--- | :--- | :--- |
| **Route 1** | `Text Only` | Text Normalization ➔ Safety ➔ Hybrid RAG | Preserves cleaned raw user text query. |
| **Route 2** | `Voice Only` | Whisper STT ➔ Safety ➔ Hybrid RAG | Transcribes speech audio into clinical text. |
| **Route 3** | `Image Only` | Gemini Vision ➔ Safety ➔ Hybrid RAG | Converts visual observations and clinical terms into query string. |
| **Route 4** | `Text + Image` | Text + Vision ➔ Fusion ➔ Safety ➔ RAG | Merges text inquiry with extracted visual features & clinical terms. |
| **Route 5** | `Voice + Image`| Whisper STT + Vision ➔ Fusion ➔ Safety ➔ RAG | Merges voice transcript with extracted visual features. |
| **Route 6** | `Full Multimodal` | Text + Voice + Vision ➔ Fusion ➔ Safety ➔ RAG | Merges text, audio transcript, and visual features into single `UnifiedQuery`. |

---

## 4. Key Architectural Components

### 4.1 Voice Transcriber (`voice/transcriber.py`)
- **Engine**: OpenAI Whisper (`base` model).
- **Fallbacks**: Gracefully converts `BytesIO` streams, temporary disk files, audio size checks (max 25MB), missing models, and empty/corrupted audio files into structured `TranscriptionResult` payloads without throwing Python tracebacks.

### 4.2 Image Interpreter (`image/interpreter.py`)
- **Engine**: Gemini Vision (`gemini-2.5-flash` API).
- **Directives**: Instructed to strictly extract objective visual observations, clinical terms, and query text while **strictly avoiding definitive clinical diagnosis**.
- **Fallbacks**: Handles non-clinical, dark, or corrupted images and returns explicit uncertainty notes.

### 4.3 Multimodal Query Fusion (`fusion/query_fusion.py`)
- **Schema**: `UnifiedQuery` storing `unified_retrieval_query`, `modalities_used`, `original_text`, `transcript`, `image_observations`, and `uncertainty_warnings`.
- **Deduplication**: Eliminates duplicate clinical keywords and combines user intent into an optimized retrieval string.

### 4.4 Medical Safety Triage (`safety/safety_layer.py`)
- **Scope**: Evaluates `UnifiedQuery` across text, transcript, and visual observations.
- **Rule Categories**: Emergency Heart / Cardiac, Severe Respiratory Distress, Stroke Symptoms, Severe Traumatic Bleeding, Self-Harm / Crisis.
- **Action**: Bypasses LLM generation and presents immediate emergency guidance when triggered.

### 4.5 Hybrid RAG Engine (`retrieval/`)
- **FAISS Dense Retriever**: `all-MiniLM-L6-v2` dense vector embeddings (Top-K=5).
- **BM25 Sparse Retriever**: Exact medical term matching (Top-K=5).
- **Reciprocal Rank Fusion**:
  \[
  RRF\_Score(d) = \frac{\alpha}{k + rank_{dense}(d)} + \frac{1 - \alpha}{k + rank_{sparse}(d)}
  \]
  where \(k = 60\) and \(\alpha = 0.5\).

---

## 5. Automated Evaluation Framework (`evaluation/`)

The system includes automated benchmark evaluation across 3 core dimensions:

1. **Retrieval Evaluation (`evaluation/retrieval_eval.py`)**:
   - Compares **FAISS vs BM25 vs Hybrid RRF**.
   - Evaluates **Precision@K**, **Recall@K**, and **Mean Reciprocal Rank (MRR)**.

2. **Multimodal Evaluation (`evaluation/multimodal_eval.py`)**:
   - Benchmarks all **6 Modality Routes**.
   - Measures end-to-end execution success rate and route latency (s).

3. **Safety Evaluation (`evaluation/safety_eval.py`)**:
   - Measures safety triage classifier metrics: **Accuracy**, **Precision**, **Recall**, **F1 Score**, and **High-Risk False Negative Rate (FNR)**.

---

## 6. Execution & Testing Summary

- **Automated Test Suite**: `pytest tests/` (16 passing test modules covering Voice, Image, Fusion, Safety, RAG, and Evaluation).
- **Streamlit Live Interface**: `streamlit run app.py` providing live modality tabs, visual processing pipeline tracker, RAG evidence inspector, and latency breakdown tables.


---

## 7. 80% Milestone Feature Additions

### 7.1 Updated System Architecture (80% Milestone)

```
+---------------------------------------------------------------------------------------------------+
|                                       INPUT MODALITIES                                            |
|  [ Direct Text Query ]         [ Audio Stream / WAV ]          [ Clinical Image / Photo ]         |
+------------------+-------------------------+-----------------------------+-----------------------+
                   |                         |                             |
                   v                         v                             v
       +-----------------------+  +---------------------+     +---------------------+
       | Text Normalizer       |  | Whisper Transcriber |     | Gemini Vision AI    |
       | & Token Cleaner       |  | (OpenAI Whisper STT)|     | Observation Engine  |
       +-----------+-----------+  +---------+-----------+     +---------+-----------+
                   |                         |                             |
                   +-------------------------+-----------------------------+
                                             |
                                             v
                          +------------------------------------------+
                          |     Multimodal Query Fusion Engine       |
                          +------------------------------------------+
                                             |
                                             v
                          +------------------------------------------+
                          |  Multi-turn Memory (Sliding Window 6T)   |
                          |  prompt_builder.py — 3000 char cap       |
                          +------------------------------------------+
                                             |
                                             v
                          +------------------------------------------+
                          |     Medical Safety Triage Check          |
                          +------------------------------------------+
                             |                              |
                    Emergency? YES                         NO
                             |                              v
              +-----------------------+     +-----------------------------+
              | Emergency Red-Flag    |     | Dual Hybrid RAG Retrieval   |
              | Warning Response      |     | (FAISS Dense + BM25 Sparse) |
              +-----------------------+     +-------------+---------------+
                                                          |
                                                          v
                                           +-----------------------------+
                                           | Reciprocal Rank Fusion      |
                                           | + Confidence Score Calc     |
                                           +-------------+---------------+
                                                         |
                                                         v
                                           +-----------------------------+
                                           | Context-Grounded Prompt     |
                                           | Builder (6-turn history)    |
                                           +-------------+---------------+
                                                         |
                                                         v
                                           +-----------------------------+
                                           | Google Gemini LLM Engine    |
                                           +-------------+---------------+
                                                         |
                                                         v
                   +----------------------------------------------------------+
                   |               Streamlit Presentation UI (80%)            |
                   |  + RAG Evidence Inspector + Confidence Badges            |
                   |  + Feedback (👍/👎) + Analytics Dashboard Tab           |
                   |  + Query Suggestions + PDF Export + New Session          |
                   |  + Knowledge Base Info Panel + Latency Metrics           |
                   +----------------------------------------------------------+
```

### 7.2 New & Modified Components

| Component | File | Change |
|-----------|------|--------|
| Prompt Builder | `generation/prompt_builder.py` | 6-turn history, 3000-char cap |
| Report Exporter | `utils/report_exporter.py` | **NEW** — fpdf2 PDF generator |
| Main App | `app.py` | All 8 milestone features integrated |

### 7.3 New Session State Keys (80% Milestone)

| Key | Type | Purpose |
|-----|------|---------|
| `feedback` | `dict[int, dict]` | Stores per-message thumbs rating + timestamp |
| `analytics` | `dict` | Session-level metrics for the Analytics Dashboard |
| `suggested_query` | `str \| None` | Holds a clicked follow-up suggestion for re-processing |

### 7.4 Data Flow: 80% Milestone

```
User Input (Text/Voice/Image)
  → Whisper STT / Gemini Vision
  → Multimodal Query Fusion
  → Sliding Window Memory (6 turns, ≤3000 chars)
  → Safety Triage
  → FAISS + BM25 (parallel)
  → RRF Fusion + Confidence Score
  → Prompt Builder (context + history)
  → Gemini LLM
  → Response Display + Confidence Badge
  → Feedback Buttons + Query Suggestions
  → Analytics Tracking
  → PDF Export (on demand)
```
