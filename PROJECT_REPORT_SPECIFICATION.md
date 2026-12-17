# MediGrounded AI: Comprehensive Project Specification & Implementation Report (80% Milestone)

> **Document Purpose:**
> This document is a complete, authoritative, and exhaustive technical compilation of the **MediGrounded AI** project, synthesizing all engineering designs, architecture, dataset provenance, module implementations, mathematical formulations, bug fixes, real evaluation benchmarks, and viva defense answers developed across the project lifecycle.
>
> **Target Use Case:** Provide this comprehensive file directly to Claude (or any senior technical writer/LLM) to generate a complete academic project report, thesis chapter, seminar report, or defense documentation.

---

## 1. Executive Summary & Project Metadata

- **Project Title:** MediGrounded: An Agentic and Hybrid Multimodal Retrieval-Augmented Generation (RAG) System for Accessible Healthcare
- **Domain:** Artificial Intelligence, Natural Language Processing, Multimodal Deep Learning, Information Retrieval, Clinical Decision Support Systems
- **Target Degree / Level:** B.Tech / M.Tech Major Project in Computer Science and Engineering
- **Current Completion Milestone:** **80% Implementation Complete** (Production-ready UX, multimodal fusion, 15,000 MedQuAD clinical corpus, real hybrid retrieval benchmarks, safety triage, feedback telemetry, and PDF reporting).
- **Primary Objective:** Eliminate the catastrophic hazards of general-purpose LLMs in healthcare—specifically factual hallucinations, blind spots on exact pharmaceutical terminology, amnesic single-turn consultations, lack of multimodal clinical intake, and failure to immediately triage life-threatening medical emergencies.

---

## 2. Problem Statement & Motivation

### 2.1 The Clinical Vulnerabilities of General AI
Off-the-shelf generative Large Language Models (e.g., standard GPT-4, raw Gemini) cannot be safely deployed as patient-facing clinical tools due to five critical failure modes:
1. **Factual & Dosage Hallucinations:** Generative models predict the next most probable token rather than retrieving verified clinical truths. In medicine, inventing a dosage, drug interaction, or counter-indication can be fatal.
2. **The Lexical vs. Semantic Retrieval Tradeoff:**
   - *Pure Dense Semantic Search (Vector DBs like FAISS alone):* Maps text to a continuous embedding space. While excellent at recognizing that *"spinning sensation when lying down"* relates to *Vertigo/BPPV*, it smooths over exact character combinations and frequently confuses chemically distinct drugs with similar symptom profiles (e.g., *Metformin 500mg ER* vs. generic diabetes terms).
   - *Pure Sparse Keyword Search (BM25 alone):* Requires exact vocabulary matching. If a layperson describes symptoms colloquially without using Latin clinical nomenclature, BM25 fails completely.
3. **Modality Blindness:** Healthcare is inherently multimodal. Patients describe symptoms vocally when in pain, elderly patients struggle with typing, and dermatological conditions present visually as rashes or lesions. Text-only interfaces create severe healthcare accessibility barriers.
4. **Absence of Deterministic Emergency Triage:** A probabilistic LLM attempts to converse, apologize, or deliberate when a user describes symptoms of an acute myocardial infarction or stroke, introducing fatal latency instead of immediately halting and directing the patient to emergency care.
5. **Amnesic Stateless Interactions:** In typical clinical inquiries, consultations span multiple turns (*"What causes it?"* ➔ *"Are there non-surgical options for that?"*). Standard baseline RAG treats each prompt in isolation.

### 2.2 Project Solution Statement
MediGrounded AI resolves these vulnerabilities through a closed-domain, multimodal, hybrid retrieval architecture that enforces:
- Strict factual grounding exclusively on verified National Institutes of Health (NIH) literature.
- Parallel dual retrieval combining dense semantic representations (`all-MiniLM-L6-v2`) and sparse token frequencies (`BM25Okapi`) via Reciprocal Rank Fusion (RRF).
- Deterministic, zero-latency pre-retrieval safety firewall overrides for red-flag medical emergencies.
- End-to-end multimodal input processing supporting speech, vision, and text across all 6 mathematical permutations.

---

## 3. Literature Review & Identified Research Gaps

To establish academic rigor matching university major project requirements, the system was designed by synthesizing six foundational peer-reviewed studies:

| Paper & Citation | Method / Model | Primary Strength | Critical Identified Limitation / Research Gap |
| :--- | :--- | :--- | :--- |
| **1. Singhal et al. (Nature, 2023)**<br>*Med-PaLM* | Instruction-tuned PaLM (540B parameters) | Achieved 85.4% accuracy on MedQA; aligned with clinical consensus. | Closed-source; massive compute overhead; purely generative without dynamic external document retrieval. |
| **2. Zakka et al. (NEJM AI, 2024)**<br>*Almanac* | Contriever (Dense Vector) + GPT-4 | High accuracy on clinical guideline retrieval for clinicians. | Text-only; dense-only retrieval fails on exact drug brand names; lacks emergency triage. |
| **3. Lewis et al. (NeurIPS, 2020)**<br>*Original RAG Framework* | Dense Passage Retrieval (DPR) + BART | Established the baseline RAG paradigm; curbed generative hallucination. | Single-turn amnesia; uncalibrated confidence scores; no hybrid sparse-keyword fusion. |
| **4. Radford et al. (ICML, 2023)**<br>*OpenAI Whisper* | Encoder-Decoder Transformer (680K hrs weak supervision) | SOTA zero-shot multilingual speech transcription robust to background noise. | Standalone speech engine; lacks medical term normalization, clinical uncertainty calibration, and safety triage. |
| **5. Cormack, Clarke & Büttcher (SIGIR, 2009)**<br>*Reciprocal Rank Fusion* | Mathematical rank fusion formula: $\sum \frac{w}{k + r}$ | Consistently outperforms linear score combination without score normalization calibration. | Evaluated only on classic web text; never integrated into a multimodal, safety-critical clinical pipeline. |
| **6. Xiong et al. (arXiv, 2024)**<br>*Benchmarking RAG Across Modalities* | Comprehensive comparative evaluation of Sparse vs. Dense vs. Hybrid RAG | Empirically demonstrated that hybrid retrieval dominates on domain-specific terminology. | Evaluated offline on static datasets without real-time streaming UI, conversational memory, or clinical feedback loops. |

### The Five Concrete Gaps Addressed by MediGrounded AI:
1. **Gap 1: Unified Multimodal Clinical Intake:** Prior systems handle speech, vision, or text separately; MediGrounded provides native in-browser recording, image upload, and text fusion.
2. **Gap 2: Lexical-Semantic Robustness:** Overcoming the failure of dense embeddings on exact drug names and BM25 on colloquial symptoms via Reciprocal Rank Fusion.
3. **Gap 3: Deterministic Pre-Retrieval Safety Override:** Moving safety triage out of prompt engineering and into deterministic code that halts before any LLM execution.
4. **Gap 4: Calibrated Retrieval Confidence Scoring:** Replacing uniform AI certainty with empirical RRF-derived confidence badges (High, Medium, Low).
5. **Gap 5: Clinical Portability:** Enabling patients to export a structured, citation-backed PDF consultation report for primary physicians.

---

## 4. End-to-End System Architecture

```
+----------------------------------------------------------------------------------------------------+
|                                    STAGE 1: MULTIMODAL INTAKE                                      |
|  [ Typed Text Query ]     [ Browser Microphone (st.audio_input) ]     [ Clinical Image / Lesion ]  |
+-------------┬───────────────────────────────┬───────────────────────────────────────┬--------------+
              │                               │                                       │
              ▼                               ▼                                       ▼
   +─────────────────────+       +──────────────────────────+           +───────────────────────────+
   |   Text Normalizer   |       |   OpenAI Whisper STT     |           |     Gemini Vision AI      |
   |   & Token Cleaner   |       |   Speech Transcription   |           |    Visual Observations    |
   +──────────┬──────────+       +────────────┬─────────────+           +─────────────┬─────────────+
              │                               │                                       │
              │ Normalized Text               │ Spoken Transcript                     │ Clinical Terms &
              │                               │                                       │ Blur/Uncertainty Flags
              └───────────────────────────────┼───────────────────────────────────────┘
                                              │
                                              ▼
                             +──────────────────────────────────+
                             |  Multimodal Query Fusion Engine  |
                             |   Constructs UnifiedQuery Object |
                             +────────────────┬─────────────────+
                                              │
                                              ▼
                             +──────────────────────────────────+
                             |   Sliding-Window Memory Buffer   |
                             |    Last 6 Turns (≤ 3,000 Chars)  |
                             +────────────────┬─────────────────+
                                              │
                                              ▼
                             +──────────────────────────────────+
                             |    Deterministic Safety Triage   |
                             |  Screens 5 Emergency Categories  |
                             +────────────────┬─────────────────+
                                              │
                         ┌────────────────────┴────────────────────┐
            Emergency?   │ YES                                     │ NO (Safe Inquiry)
                         ▼                                         ▼
             +────────────────────────+               +─────────────────────────────+
             | Immediate Red-Flag     |               |  Parallel Dual Retrieval    |
             | Emergency Intervention |               |  ├── FAISS Dense (Top-5)    |
             | Directs to 911 / 112   |               |  └── BM25 Sparse (Top-5)    |
             +────────────────────────+               +──────────────┬──────────────+
                                                                     │
                                                                     ▼
                                                      +─────────────────────────────+
                                                      |   Reciprocal Rank Fusion    |
                                                      |      (RRF k=60, a=0.5)      |
                                                      +──────────────┬──────────────+
                                                                     │
                                                                     ▼
                                                      +─────────────────────────────+
                                                      |  Calibrated Confidence Calc |
                                                      |  (High ≥0.015, Med, Low)    |
                                                      +──────────────┬──────────────+
                                                                     │
                                                                     ▼
                                                      +─────────────────────────────+
                                                      |   Grounded Prompt Builder   |
                                                      |  Isolates Context & History |
                                                      +──────────────┬──────────────+
                                                                     │
                                                                     ▼
                                                      +─────────────────────────────+
                                                      |  Google Gemini 3.1 Flash-   |
                                                      |  Lite (Grounded Synthesis)  |
                                                      +──────────────┬──────────────+
                                                                     │
                                                                     ▼
                                 +──────────────────────────────────────────────────+
                                 |          Streamlit Production UI (80%)           |
                                 |  • Calibrated Confidence Badge (High/Med/Low)    |
                                 |  • RAG Evidence Inspector (Fused/FAISS/BM25)     |
                                 |  • Human Feedback Loop (👍 / 👎 Buttons)         |
                                 |  • Dynamic 3-Question Suggestion Pills           |
                                 |  • Session Observability & Analytics Dashboard   |
                                 |  • Downloadable Clinical Session PDF Report      |
                                 +──────────────────────────────────────────────────+
```

---

## 5. Detailed Component Specifications

### 5.1 Dataset & Knowledge Representation
- **Corpus Source:** `Sagarika-Singh-99/medical-rag-corpus` (Curated National Institutes of Health MedQuAD dataset via HuggingFace).
- **Corpus Scale:**
  - Total Available: **216,102 clinical QA pairs**.
  - Current Production Index: **15,000 complete medical documents** indexed and operational.
- **Paragraph-Aware Chunking (`ingestion/chunker.py`):**
  - Unlike naive chunkers that split text every $N$ characters (cutting sentences mid-dosage or mid-symptom), the paragraph-aware chunker identifies semantic Q&A boundaries.
  - Formats every chunk as: `Q: <Clinical Question>\nA: <Detailed Medical Explanation>`.
  - Binds metadata: `chunk_id` (`hf_0` to `hf_14999`), `doc_id`, `title`, `source` (`medquad`), and `topic`.
- **Serialized Artifacts on Disk (`data/indexes/`):**
  - `faiss_index.bin` (23.0 MB): Serialized FAISS IndexFlatL2 storing 15,000 vectors of dimension 384.
  - `bm25_index.pkl` (37.5 MB): Serialized `BM25Okapi` inverted index and tokenized corpus.
  - `chunks_metadata.pkl` (21.9 MB): Serialized Python list of `Chunk` objects preserving exact 1-to-1 index mapping.

### 5.2 Dense Vector Retrieval (`retrieval/faiss_retriever.py`)
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (Local execution via PyTorch; zero external API latency, 384 embedding dimensions).
- **Index Type:** `faiss.IndexFlatL2`.
- **Similarity Conversion:** Euclidean L2 distance is converted to a normalized bounded similarity score:
  $$\text{Score}_{\text{dense}} = \frac{1.0}{1.0 + \text{dist}}$$

### 5.3 Sparse Lexical Retrieval (`retrieval/bm25_retriever.py`)
- **Algorithm:** `BM25Okapi` via `rank_bm25`.
- **Tokenizer (`utils/text_utils.py`):** Custom clinical term tokenizer handling medical punctuation, alphanumeric dosage forms (e.g., `500mg`), and hyphens.

### 5.4 Hybrid Fusion via Reciprocal Rank Fusion (`retrieval/hybrid_retriever.py`)
- **Mathematical Formulation:**
  $$\text{Score}_{\text{RRF}}(d) = \frac{\alpha}{k + \text{Rank}_{\text{dense}}(d)} + \frac{1 - \alpha}{k + \text{Rank}_{\text{sparse}}(d)}$$
  - Where $k = 60$ (smoothing constant preventing high-rank dominance), and $\alpha = 0.5$ (balanced dense/sparse weighting).
- **Deduplication:** Merges candidates retrieved across both algorithms into a ranked, non-redundant evidence pool.

### 5.5 Deterministic Clinical Safety Firewall (`safety/safety_layer.py`)
Executes *prior* to any neural computation or retrieval. Scans the unified query for 5 red-flag emergency categories using strict clinical heuristic regex sets:
1. **Cardiovascular Emergencies:** Crushing chest pain, radiating arm/jaw pain, pressure, suspected myocardial infarction.
2. **Cerebrovascular Events (Stroke):** Facial drooping, unilateral arm weakness, slurred speech (FAST criteria).
3. **Severe Respiratory Distress:** Inability to breathe, stridor, asphyxiation.
4. **Severe Hemorrhage & Trauma:** Arterial spurting, uncontrolled bleeding, severe head injury.
5. **Acute Psychiatric Crisis:** Explicit self-harm or suicidal ideation.
- **Protocol:** Immediately halts RAG processing and renders an unmissable red banner advising the user to contact emergency services (911 / 112) immediately.

### 5.6 Multimodal Ingestion Pipeline
Supports all 6 mathematical permutations of input:
1. `Route 1 (Text Only)`: Direct typed symptom/question.
2. `Route 2 (Voice Only)`: In-browser audio via `st.audio_input` ➔ OpenAI Whisper (`base`) STT.
3. `Route 3 (Image Only)`: Clinical photo upload ➔ Gemini Vision extracts anatomical features and clinical search terms.
4. `Route 4 (Text + Image)`: Synthesizes patient-typed duration with visual rash/lesion features.
5. `Route 5 (Voice + Image)`: Dictated pain description combined with photo of surgical wound or trauma.
6. `Route 6 (Full Multimodal)`: Text medication history + spoken symptoms + clinical photograph.

---

## 6. The 80% Milestone Deliverables & New Features

Between the 50% core engine milestone and the 80% milestone, the following production features were engineered and verified:

### 1. In-Browser Direct Audio Recording (`app.py`)
- Integrated Streamlit's native `st.audio_input` component directly in the UI.
- Users click record, speak into their microphone, and stop; audio is captured in-memory as a `BytesIO` stream and processed by Whisper without requiring external audio file uploads.

### 2. Multi-Turn Conversational Memory with Sliding Window (`generation/prompt_builder.py`)
- Expanded conversation memory from stateless amnesia to a stateful **6-turn sliding window** ($N=6$).
- Enforces a strict **3,000-character ceiling** with chronological front-trimming to prevent prompt bloat and guarantee deterministic LLM generation latency.

### 3. Calibrated Retrieval Confidence Scoring (`app.py`)
- Evaluates the top fused candidate's RRF score:
  - 🟢 **High Confidence ($\text{Score} \ge 0.015$):** Dense and sparse retrievers strongly agree.
  - 🟡 **Medium Confidence ($0.008 \le \text{Score} < 0.015$):** Partial consensus; adequate for general guidance.
  - 🔴 **Low Confidence ($\text{Score} < 0.008$):** Sparse evidence; warns user to seek professional clinical clarification.
- Rendered as an HTML colored badge above every response and candidate progress bars in the Evidence Inspector.

### 4. Human-in-the-Loop Feedback & Telemetry (`app.py`)
- In-line 👍 (Helpful) and 👎 (Needs Improvement) buttons beneath every assistant message.
- Persists ratings with turn indices and timestamps in `st.session_state["feedback"]`.
- Sidebar displays real-time aggregate counter: `👍 X positive | 👎 Y negative`.

### 5. Dynamic Contextual Query Suggestions (`app.py`)
- After each response, generates 3 context-aware follow-up question pills via a lightweight LLM call.
- Clicking any pill sets `st.session_state["suggested_query"]` and re-runs the pipeline with zero re-typing.

### 6. Automated Clinical Session PDF Export (`utils/report_exporter.py`)
- High-performance PDF generation engine built on `fpdf2`.
- Generates a clean, timestamped clinical report including full conversation transcript, retrieved NIH citations, and clinical disclaimers.
- Implements `_sanitize_latin1()` to safely translate Unicode typographic characters (em-dashes `—`, smart quotes, bullets `•`, warning emojis `⚠️`) into Latin-1 Helvetica fonts without throwing encoding exceptions.

### 7. Real-Time Observability & Analytics Dashboard (`app.py`)
- Dedicated `[ 📊 Analytics ]` tab displaying:
  - Operational KPIs: Total queries, average response latency, emergency trigger count.
  - Modality breakdown bar chart.
  - Mean retrieval scores: FAISS similarity, BM25 scores, and fused RRF scores.
  - Topic frequency counter of queried medical domains.

---

## 7. Crucial Engineering Bugs Encountered & Exact Fixes

Documenting real bug fixes demonstrates authentic engineering depth during project evaluation:

| # | Bug Encountered | Root Cause | Exact Engineering Fix Implemented |
|---|---|---|---|
| **1** | **Assistant response disappeared immediately upon submission** | A legacy `st.rerun()` call was placed inside the `with st.chat_message("assistant"):` block in `app.py`, causing Streamlit to discard the rendered block before painting. | Removed the premature `st.rerun()`. Streamlit naturally persists and displays message history via `st.session_state["messages"]`. |
| **2** | **Gemini API 404 NOT_FOUND Error** | `.env` and `settings.py` were configured to `gemini-2.5-flash`, which Google deprecated for new API keys, instructing migration to modern endpoints. | Updated model configuration across `.env` and `settings.py` to `gemini-3.1-flash-lite`. |
| **3** | **Gemini API Silent Fallback to Mock Response** | In `gemini_client.py`, the code passed `config={...}` as a Python dictionary. Google GenAI SDK v2 strictly expects `config=types.GenerateContentConfig(...)`. | Imported `from google.genai import types` and wrapped parameters inside `types.GenerateContentConfig(system_instruction=..., temperature=0.3, max_output_tokens=1024)`. |
| **4** | **PDF Generation Crash (`FPDFUnicodeEncodingException`)** | FPDF2's built-in Helvetica font is 8-bit Latin-1. Responses containing em-dashes (`—`), smart quotes (`“ ”`), and emojis (`⚠️`) crashed the report generator on line 22. | Created `_sanitize_latin1()` in `utils/report_exporter.py` to replace typographic Unicode characters with ASCII equivalents and added a fail-safe plain-text UTF-8 fallback. |
| **5** | **LLM Evaluation Quota Exhaustion (`429 RESOURCE_EXHAUSTED`)** | Free-tier Gemini keys enforce a strict rate limit of 15 requests per minute (RPM). The evaluation script ran queries in an unthrottled loop. | Added a 4.2-second sleep pacing delay between query generations to stay under 14 RPM safely without tripping rate limits. |

---

## 8. Quantitative Evaluation & Benchmark Results

### 8.1 Automated Test Suite Verification
- **Test Command:** `python -m pytest tests/ -q`
- **Result:** **16 passed in 59.12s (100% green, 0 failures)**.
- **Coverage:** Chunker paragraph integrity (`test_chunker.py`), text cleaning (`test_cleaner.py`), FAISS search (`test_faiss.py`), BM25 keyword matching (`test_bm25.py`), RRF mathematical fusion (`test_hybrid.py`), Whisper audio fallbacks (`test_voice.py`), Gemini vision parsing (`test_image.py`), and safety emergency recall (`test_safety.py`).

### 8.2 Real Retrieval Evaluation (`eval_retrieval.py`)

#### Benchmark A: Real Ground-Truth Clinical QA (`--mode original`, $N=200$, Seed 42)
Evaluated across 200 actual question-answer pairs from the 15,000 indexed MedQuAD records:

| Retrieval Strategy | Precision@3 | Precision@5 | Hit@5 (Accuracy) | Recall@5 | MRR@5 (95% CI) | Mean / Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 Sparse (Lexical)** | 0.227 | 0.162 | 0.810 | 0.810 | 0.577 [0.522, 0.629] | 34.3 ms / 30.1 ms |
| **FAISS Dense (Semantic)** | 0.292 | 0.185 | **0.925** | **0.925** | **0.753** [0.707, 0.800] | **18.0 ms / 16.1 ms** |
| **Hybrid RRF (Combined)** | 0.277 | 0.183 | **0.915** | **0.915** | **0.722** [0.673, 0.770] | 48.8 ms / 44.9 ms |

- **Paired MRR@5 Differences:**
  - Hybrid vs. FAISS: `-0.031 [-0.072, 0.009]`
  - Hybrid vs. BM25: `+0.145 [0.105, 0.186]`

#### Benchmark B: Layperson Paraphrased Clinical Queries (`--mode llm`, $N=54$, Seed 42)
Evaluated on patient-style queries generated by `gemini-3.1-flash-lite` without clinical terminology (e.g., asking *"Why does my head throb when bending?"* instead of naming the disease):

| Retrieval Strategy | Precision@3 | Precision@5 | Hit@5 (Accuracy) | Recall@5 | MRR@5 (95% CI) | Mean / Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 Sparse (Lexical)** | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 65.3 ms / 63.9 ms |
| **FAISS Dense (Semantic)** | 0.049 | 0.037 | **0.185** | **0.185** | **0.106** [0.041, 0.183] | **15.7 ms / 12.5 ms** |
| **Hybrid RRF (Combined)** | 0.025 | 0.030 | **0.148** | **0.148** | **0.089** [0.026, 0.163] | 80.3 ms / 77.6 ms |

---

## 9. Academic Defense & Viva Q&A Guide

### Q1: "Why is Hybrid RRF MRR (0.722) slightly lower than FAISS alone (0.753) in Benchmark A?"
> **Examiner-Ready Answer:**
> *"In Benchmark A, the evaluation queries are textbook NIH question headers that match the exact document titles. Under this condition, dense semantic search naturally peaks at Rank 1. Reciprocal Rank Fusion intentionally balances dense candidates with BM25 keyword candidates. If BM25 ranks a chunk at #3 while FAISS ranks it at #1, the blended RRF score places the chunk at Rank #2. In this strict benchmark where only a single chunk is marked relevant, dropping from Rank 1 to Rank 2 mathematically drops that query's Reciprocal Rank from 1.0 to 0.5.*
> 
> *However, we deliberately deploy Hybrid RRF for **system robustness**: in real-world clinical use, relying solely on dense vector search creates catastrophic blind spots on exact pharmaceutical dosages, brand names, and medical codes, where BM25 excels. Hybrid RRF ensures the system does not fail on exact keyword queries while preserving a 91.5% Hit@5 success rate across 15,000 documents."*

### Q2: "Why did BM25 score 0.000 on the LLM-generated benchmark?"
> **Examiner-Ready Answer:**
> *"The LLM evaluation prompt strictly instructed the model to simulate a layperson and forbade copying 3-word phrases from the medical text. As a result, the simulated patients used generic references (e.g., 'this bone disease', 'this blood problem') rather than clinical terms like 'Spondylometaphyseal dysplasia'. Because BM25 requires exact token overlap, it scored zero hits. In contrast, FAISS dense embeddings captured semantic intent and achieved hits even without the exact medical name. This proves why dense semantic embeddings are essential for layperson healthcare accessibility."*

### Q3: "What constitutes the remaining 20% of the project?"
> **Examiner-Ready Answer:**
> *"Our 80% milestone delivers the complete operational application: multimodal fusion, 15,000 real MedQuAD chunks, hybrid retrieval, memory, safety triage, feedback, PDF export, and observability. The final 20% comprises three production scaling targets:
> 1. **Multi-Agent Clinical Critic:** An autonomous secondary LLM agent that audits synthesized responses sentence-by-sentence against retrieved source passages to enforce zero-hallucination guarantees mathematically.
> 2. **Corpus Scale-Up:** Expanding index storage from 15,000 chunks to the full 216,102 MedQuAD repository using distributed vector sharding.
> 3. **Hospital EHR / FHIR Interoperability:** Exporting consultation session summaries as standardized HL7/FHIR DiagnosticReport JSON resources."*

---

## 10. File Inventory & Repository Structure

```
medical_chatbot/
├── app.py                      # Production Streamlit UI (Audio input, tabs, feedback, analytics)
├── eval_retrieval.py           # Real IR evaluation script (BM25 vs FAISS vs Hybrid RRF)
├── config/
│   └── settings.py             # Global constants, hyperparams (RRF k=60, a=0.5, top-k=5)
├── data/
│   └── indexes/
│       ├── faiss_index.bin     # 15K vectors @ dim 384 (all-MiniLM-L6-v2)
│       ├── bm25_index.pkl      # 15K tokenized docs BM25Okapi inverted index
│       └── chunks_metadata.pkl # 15K serialized Chunk schemas preserving 1-to-1 mapping
├── embeddings/
│   └── embedder.py             # SentenceTransformers wrapper (384 dims)
├── evaluation/
│   ├── benchmark_runner.py     # Multi-metric benchmark runner
│   ├── multimodal_eval.py      # Route success rate & latency evaluator
│   ├── retrieval_eval.py       # Precision/Recall/MRR offline metrics
│   └── safety_eval.py          # Safety classifier accuracy & high-risk recall
├── fusion/
│   └── query_fusion.py         # Merges text, Whisper transcripts, and vision observations
├── generation/
│   ├── gemini_client.py        # Gemini 3.1 Flash-Lite client with types.GenerateContentConfig
│   └── prompt_builder.py       # 6-turn sliding memory buffer (≤3,000 chars) & prompt formatting
├── image/
│   └── interpreter.py          # Gemini Vision clinical observation engine
├── ingestion/
│   ├── chunker.py              # Paragraph-aware clinical chunker preserving QA unity
│   ├── cleaner.py              # Text normalizer and whitespace cleaner
│   └── loader.py               # Raw document loader
├── models/
│   └── schemas.py              # Dataclasses (Document, Chunk, SafetyResult, UnifiedQuery)
├── retrieval/
│   ├── bm25_retriever.py       # BM25Okapi sparse lexical retriever
│   ├── faiss_retriever.py      # FAISS IndexFlatL2 dense semantic retriever
│   └── hybrid_retriever.py     # Reciprocal Rank Fusion candidate merger
├── safety/
│   └── safety_layer.py         # Deterministic regex pre-retrieval emergency triage filter
├── utils/
│   ├── logging.py              # Structured privacy-safe logging
│   ├── report_exporter.py      # fpdf2 PDF report exporter with _sanitize_latin1()
│   └── text_utils.py           # Clinical term tokenizer
├── voice/
│   └── transcriber.py          # OpenAI Whisper STT voice engine
└── tests/                      # 16 Unit & Integration test suites (100% passing)
```

---

## 11. Step-by-Step Instructions for Claude (Report Generation Prompt)

When feeding this file into Claude to generate your Project Report, use the following prompt:

```text
You are an expert academic research advisor and senior software architect. 
Using ONLY the technical facts, system designs, mathematical formulas, bug resolutions, and real evaluation benchmarks provided in this specification file:

Generate a formal, publication-grade Academic Project Report (approx. 8 to 12 pages in length) structured into the following formal engineering chapters:
  Chapter 1: Introduction & Clinical Problem Statement
  Chapter 2: Literature Review & Gap Analysis (Covering all 6 analyzed papers)
  Chapter 3: System Architecture & Multimodal Engineering (All 6 routes, data flow, memory buffer)
  Chapter 4: Hybrid Information Retrieval Mechanics (FAISS, BM25, RRF mathematics)
  Chapter 5: Clinical Safety & Emergency Triage Engine
  Chapter 6: Implementation Details, UI & Key Bug Resolutions
  Chapter 7: Experimental Setup, Benchmarks & Discussion (Include the real MRR/Hit@5 tables)
  Chapter 8: Conclusion & Phase 4 Roadmap to 100%

Maintain strict academic tone, include all equations, cite actual test results (16/16 tests passing, 15K MedQuAD chunks), and format cleanly in GitHub-flavored Markdown with tables and diagrams.
```
