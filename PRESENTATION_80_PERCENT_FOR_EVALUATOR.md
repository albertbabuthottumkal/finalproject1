# PROMPT FOR CLAUDE: Generate 10-Minute Complete Project Presentation (Up to 80% Implementation) for an External Evaluator

> **Instructions for Claude:**
> You are a senior AI research engineer and executive presentation designer. Transform this comprehensive blueprint into a complete, professional, 10-minute slide deck (PowerPoint / Marp Markdown format).
>
> **CRITICAL CONTEXT & AUDIENCE:**
> - **The Audience:** An **External Evaluator / Examiner**. They have **ZERO prior context** about this project.
> - **Goal:** Explain the entire system from first principles—what it is, why it was created, how the multimodal pipeline works, how hybrid search operates, the clinical safety layer, and every feature built up to the current **80% completed state**.
> - **Tone:** Academic, technically rigorous, clinically responsible, and professional.
> - **Time Budget:** Exactly **10 minutes** total (~45 to 60 seconds per slide across 12 structured slides + 1 demo/conclusion slide).
> - **Requirements:** Include layout design guidance, clear visual schematics, key technical bullet points, and an **exact word-for-word speaker script** for each slide so the presenter can speak confidently without exceeding the time limit.

---

## Slide 1: Title & Project Identity
- **Target Timing:** 0:00 - 0:40 (40 seconds)
- **Slide Title:** MediGrounded: Multimodal Medical Question-Answering System
- **Subtitle:** An Evidence-Grounded Hybrid Retrieval-Augmented Generation (RAG) Architecture for Multimodal Healthcare Inquiries
- **Presenter:** [Your Name / Candidate ID / Department]
- **Visual Design:**
  - Clean, high-contrast clinical dark theme (Slate Navy `#0F172A`, Medical Cyan `#06B6D4`, Emerald `#10B981`).
  - Hero visual: Three input vectors (Text, Audio Waveform, Clinical Image) converging into an AI reasoning core with an authoritative shield badge: "100% Grounded • NIH MedQuAD Corpus".
- **Slide Content:**
  - **Project Nature:** Multimodal Retrieval-Augmented Generation (RAG) for preliminary healthcare information.
  - **Input Modalities Supported:** Direct Text, Spoken Voice Audio (OpenAI Whisper), and Clinical Photos (Gemini Vision).
  - **Core Innovation:** Dual-retrieval (Dense Semantic + Sparse Keyword) with Reciprocal Rank Fusion, deterministic pre-retrieval emergency triage, and sliding conversational memory.
  - **Current Project Status:** **80% Implementation Completed** (Production-grade UX, full retrieval engine, real clinical dataset, and observability suite).
- **Speaker Script (Verbatim):**
  > "Respected evaluator, good morning. Today, I am presenting our project: a Multimodal Medical Question-Answering system based on Hybrid Retrieval-Augmented Generation, currently implemented to our 80% milestone. In healthcare, patient inquiries are diverse—people type descriptions, speak when in distress, or share photographs of visible symptoms. Standard AI models hallucinate medical claims and cannot be safely trusted. Our system solves this by integrating speech recognition, computer vision, and hybrid semantic retrieval grounded exclusively on 15,000 peer-reviewed NIH medical documents, backed by a strict deterministic safety layer. Let me walk you through the motivation, architecture, and complete implementation we have achieved to date."

---

## Slide 2: The Core Problem & Motivation
- **Target Timing:** 0:40 - 1:30 (50 seconds)
- **Slide Title:** Why General AI Fails in Healthcare
- **Visual Design:** 
  - Split comparison screen: 
    - Left (Red tint): "The Dangers of Black-Box LLMs"
    - Right (Green tint): "Our Grounded RAG Solution"
- **Slide Content:**
  - **The Healthcare Dilemma:**
    - **Hallucination Risk:** Standard LLMs (e.g., vanilla GPT/Gemini) generate plausible-sounding but factually incorrect dosages, drug interactions, and diagnoses.
    - **Single-Modality Blindness:** Text-only chatbots ignore vital visual cues (skin lesions, swelling) and vocal inflections.
    - **Keyword vs. Semantic Tradeoff:** Pure vector search misses exact pharmaceutical names (e.g., 'Metformin'), while pure keyword search misses colloquial descriptions (e.g., 'spinning room' for 'vertigo').
    - **Absence of Clinical Safety Triage:** Generative models often deliberate or apologize during active life-threatening emergencies instead of immediately directing the user to critical emergency care.
  - **Our Solution:** A closed-domain Hybrid Multimodal RAG architecture with a deterministic safety firewall, calibrated confidence metrics, and strict factual grounding.
- **Speaker Script (Verbatim):**
  > "To understand our project, we must look at why off-the-shelf AI cannot be deployed in healthcare. When a patient asks an AI about medication or chest pain, three fatal flaws emerge. First, standard LLMs hallucinate—they invent drug dosages and cite non-existent studies. Second, they are text-centric, whereas clinical questions often involve voice descriptions or photographs of rashes. Third, pure vector search fails on rare drug names, while keyword search fails when patients use everyday phrasing. Crucially, in life-threatening emergencies, a generative model must never deliberate. Our system addresses these failures systematically through closed-domain grounding and deterministic safety overrides."

---

## Slide 3: The Complete End-to-End System Architecture
- **Target Timing:** 1:30 - 2:35 (65 seconds)
- **Slide Title:** Architectural Pipeline: From Multimodal Input to Grounded Output
- **Visual Design:** Full-width high-resolution architectural schematic showing the clean 6-stage pipeline.
- **System Flow Diagram:**
  ```
  [Stage 1: Multimodal Ingestion]
     ├── Direct User Text
     ├── Voice Audio (WAV/MP3) ────► OpenAI Whisper STT Engine
     └── Clinical Photo (JPEG/PNG) ──► Gemini Vision Feature Extractor
                   │
                   ▼
  [Stage 2: Multimodal Query Fusion]
     └── Merges text, audio transcript & visual features into UnifiedQuery
                   │
                   ▼
  [Stage 3: Sliding-Window Conversational Memory]
     └── 6-Turn Dialogue History (Capped at 3,000 characters)
                   │
                   ▼
  [Stage 4: Deterministic Medical Safety Triage]
     ├── (Emergency Detected) ──► IMMEDIATE Red-Flag Directive (Bypasses LLM)
     └── (Safe Inquiry)
                   │
                   ▼
  [Stage 5: Dual Hybrid RAG Retrieval Engine]
     ├── Dense Vector Search: FAISS (all-MiniLM-L6-v2) Top-5
     └── Sparse Lexical Search: BM25 (Rank-BM25Okapi) Top-5
                   │
                   ▼
  [Stage 6: Reciprocal Rank Fusion (RRF) & Confidence Calibration]
                   │
                   ▼
  [Stage 7: Context-Grounded LLM Synthesis & Presentation UI]
     ├── Grounded Prompt ──► Google Gemini 3.1 Flash-Lite Engine
     └── Interactive Streamlit Interface (Evidence Inspector, Feedback, PDF)
  ```
- **Speaker Script (Verbatim):**
  > "Here is our complete end-to-end architecture. In Stage 1, we accept three modalities: typed text, voice recordings, and clinical images. Voice is transcribed using OpenAI Whisper, while images are analyzed by Gemini Vision to extract objective clinical terms without making premature diagnoses. In Stage 2, our Multimodal Fusion Engine combines these into a single unified clinical query. In Stage 3, this query is contextualized using a 6-turn sliding memory buffer. In Stage 4, before any neural computation occurs, a deterministic Safety Triage Layer screens for life-threatening symptoms. Safe queries proceed to Stage 5—our parallel dual retriever—which queries FAISS and BM25 simultaneously over 15,000 real medical records. Finally, in Stage 6, Reciprocal Rank Fusion merges these results, calculates a confidence score, and passes the grounded context to Gemini for final response synthesis."

---

## Slide 4: Real Clinical Knowledge Base & Paragraph Chunking
- **Target Timing:** 2:35 - 3:25 (50 seconds)
- **Slide Title:** Corpus Engineering: Grounding on MedQuAD NIH Data
- **Visual Design:** 
  - Top: 3 Metric KPI Cards: "216,102 Total NIH Records", "15,000 Ingested Chunks", "384-Dim Embedding Space".
  - Bottom: Diagram illustrating the Paragraph-Aware Ingestion and Chunking pipeline.
- **Slide Content:**
  - **Dataset Origin:** National Institutes of Health (NIH) MedQuAD corpus via HuggingFace (`Sagarika-Singh-99/medical-rag-corpus`).
  - **Curated Content:** Authoritative question-answer pairs covering diseases, pharmaceutical drugs, surgical procedures, and diagnostic tests.
  - **Intelligent Chunking Engine (`ingestion/chunker.py`):**
    - Avoids arbitrary character splitting which cuts medical sentences in half.
    - Preserves semantic QA boundaries, document title, topic tags, and source provenance.
  - **Persistent Dual Index Storage:**
    - **Dense Index:** `data/indexes/faiss_index.bin` (FAISS FlatIP inner-product index, 384 dimensions).
    - **Sparse Index:** `data/indexes/bm25_index.pkl` (Tokenized BM25Okapi inverted index).
- **Speaker Script (Verbatim):**
  > "Rather than using synthetic or toy data, our system is grounded in real clinical literature from the National Institutes of Health MedQuAD repository. This corpus contains over 216,000 certified medical QA records. In our ingestion pipeline, we engineered a paragraph-aware chunker that preserves the semantic boundaries between symptoms, causes, and treatments, ensuring medical context is never fragmented across sentence breaks. We embedded 15,000 records using the all-MiniLM-L6-v2 transformer model into a 384-dimensional FAISS vector database, while simultaneously building an inverted BM25 index for exact vocabulary matching."

---

## Slide 5: The 6 Multimodal Interaction Routes
- **Target Timing:** 3:25 - 4:15 (50 seconds)
- **Slide Title:** Complete Multimodal Flexibility: 6 Supported Routes
- **Visual Design:** Matrix table with route icons, pipeline components, and real-world clinical examples.
- **Slide Content:**
| Route ID | Input Modalities | Processing Mechanics | Clinical Scenario |
| :--- | :--- | :--- | :--- |
| **Route 1** | `Text Only` | Text Normalization ➔ Safety ➔ RAG | Patient types: *"What causes persistent dizziness after standing?"* |
| **Route 2** | `Voice Only` | Whisper STT ➔ Fusion ➔ Safety ➔ RAG | Patient with arthritis or visual impairment dictates symptoms via microphone. |
| **Route 3** | `Image Only` | Gemini Vision ➔ Feature Extraction ➔ RAG | Patient uploads photo of an unexplained dermal rash or lesion. |
| **Route 4** | `Text + Image` | Text + Vision Fusion ➔ Safety ➔ RAG | Photo of a swollen joint + typed text: *"Swelling started 2 days after hiking."* |
| **Route 5** | `Voice + Image` | Audio Transcript + Vision ➔ RAG | Audio: *"It throbs and itches"* + image of a localized burn. |
| **Route 6** | `Full Multimodal` | Text + Audio + Vision ➔ Unified Query | Typed medication history + spoken symptom description + photo of rash. |
- **Speaker Script (Verbatim):**
  > "A major strength of our architecture is that it natively supports all 6 mathematical permutations of input modalities. A patient can interact via text alone, voice alone, or image alone. More impressively, they can combine them. For instance, in Route 4, a patient uploads a photo of an inflamed insect bite and types how long it has been present. In Route 6, they can provide a typed medical history, speak their current pain level, and attach a photo. Our fusion engine normalizes these varied inputs, extracts objective clinical features, flags any visual image blur, and merges everything into a unified clinical query."

---

## Slide 6: Dual Hybrid Retrieval & Reciprocal Rank Fusion (RRF)
- **Target Timing:** 4:15 - 5:05 (50 seconds)
- **Slide Title:** Why Hybrid Search? FAISS + BM25 + Reciprocal Rank Fusion
- **Visual Design:** 
  - Left: Venn diagram showing Dense Semantic Search overlapping with Sparse Lexical Search.
  - Right: Mathematical formulation of Reciprocal Rank Fusion (RRF) with parameter values.
- **Slide Content:**
  - **The Complementary Retrieval Problem:**
    - **FAISS (Dense):** Understands conceptual synonyms. When a patient says *"I feel like the room is spinning"*, FAISS maps it to *Vertigo / BPPV*.
    - **BM25 (Sparse):** Performs exact keyword matching. Critical when a patient specifies rare brand-name medications like *Metformin 500mg* or specific genetic syndromes where vector embeddings can be diffuse.
  - **Reciprocal Rank Fusion Formulation:**
    $$\text{RRF\_Score}(d) = \sum_{m \in \{\text{Dense}, \text{Sparse}\}} \frac{w_m}{k + \text{Rank}_m(d)}$$
    - System Parameters: Smoothing constant $k = 60$, balanced weighting $\alpha = 0.5$.
  - **Outcome:** Eliminates single-retriever bias, deduplicates candidates, and produces an authoritative top-5 evidence pool.
- **Speaker Script (Verbatim):**
  > "Let us examine our retrieval engine. Relying solely on vector embeddings is dangerous in healthcare because dense embeddings can conflate distinct medications with similar naming conventions. Conversely, keyword search fails when a patient describes symptoms colloquially. We solved this through Dual Hybrid Retrieval. We run dense vector search on FAISS and sparse keyword search on BM25 in parallel. We then merge their ranked candidate lists using Reciprocal Rank Fusion. This mathematical formula rewards documents that rank highly across both semantic meaning and exact clinical terminology, ensuring superior precision."

---

## Slide 7: Deterministic Clinical Safety & Emergency Triage
- **Target Timing:** 5:05 - 5:50 (45 seconds)
- **Slide Title:** Safety-First Architecture: Deterministic Red-Flag Triage
- **Visual Design:** Flow diagram showing a safe query passing through to RAG vs. an emergency query triggering an immediate red-screen override.
- **Slide Content:**
  - **Deterministic Pre-Retrieval Firewall:**
    - Executes *prior* to any vector search or generative LLM invocation.
    - Zero hallucination risk: Built on deterministic clinical rule sets, not probabilistic prompts.
  - **5 Critical Emergency Categories Screened:**
    1. **Cardiovascular:** Crushing chest pressure, radiating left-arm pain, shortness of breath.
    2. **Cerebrovascular / Stroke:** Facial drooping, unilateral arm weakness, slurred speech (FAST criteria).
    3. **Respiratory Failure:** Severe dyspnea, choking, stridor.
    4. **Severe Hemorrhage & Trauma:** Uncontrolled arterial bleeding, major head trauma.
    5. **Acute Psychiatric Crisis:** Explicit self-harm or suicidal ideation.
  - **Protocol Action:** Immediate visual alert with local emergency hotline instructions (911 / 112), halting further AI generation.
- **Speaker Script (Verbatim):**
  > "In medical software, safety is paramount. An AI chatbot must never attempt to diagnose or answer conversational questions when a patient is suffering an acute emergency. We engineered a deterministic Safety Triage Layer that intercepts every unified query before it ever reaches the retrieval or LLM engines. If a user describes crushing chest pain, symptoms of an acute stroke, or respiratory distress, the system immediately halts the RAG pipeline and displays an unmistakable emergency alert directing them to call emergency services. This eliminates generative delay and ensures zero hallucination during life-threatening events."

---

## Slide 8: The 80% Milestone Leap: Memory & Confidence Calibration
- **Target Timing:** 5:50 - 6:40 (50 seconds)
- **Slide Title:** 80% Implementation: Conversational Memory & Confidence Badging
- **Visual Design:** 
  - Left: Sliding memory window diagram (6 turns, 3,000 character limit).
  - Right: Calibrated Confidence Badge tiers (🟢 High, 🟡 Medium, 🔴 Low) with visual UI screenshots.
- **Slide Content:**
  - **Sliding-Window Conversational Memory (`prompt_builder.py`):**
    - Previous state was single-turn stateless.
    - Implemented a stateful **6-turn sliding memory window** ($N=6$).
    - Enforces a strict **3,000-character ceiling** with chronological front-trimming to prevent prompt bloat while preserving clinical context.
    - Enables natural follow-ups: *"What are the side effects of that medication?"* understands *"that medication"* from prior turns.
  - **Calibrated Retrieval Confidence Engine:**
    - Computes confidence directly from the top candidate's RRF fused score.
    - 🟢 **High Confidence ($\ge 0.015$):** Dense and sparse retrievers strongly agree.
    - 🟡 **Medium Confidence ($0.008 - 0.015$):** Partial document consensus.
    - 🔴 **Low Confidence ($< 0.008$):** Sparse evidence; explicitly advises clinical follow-up.
- **Speaker Script (Verbatim):**
  > "Now let us focus on what we accomplished in our 80% milestone. Prior to this, our system operated in single-turn mode. In clinical consultations, patients naturally ask follow-up questions. We implemented a sliding-window memory buffer that tracks the last 6 turns, bounded by a 3,000-character ceiling to guarantee deterministic prompt latency. Furthermore, we implemented a Calibrated Confidence Score. The system calculates an empirical score from the Reciprocal Rank Fusion distribution and displays a clear badge—High, Medium, or Low confidence—so the user immediately knows how strongly the retrieved literature supports the response."

---

## Slide 9: 80% Milestone: Human Feedback & Clinical PDF Export
- **Target Timing:** 6:40 - 7:30 (50 seconds)
- **Slide Title:** 80% Implementation: Human Feedback Loop & Session PDF Export
- **Visual Design:** 
  - Left: UI mockup of in-line 👍 / 👎 buttons and the sidebar real-time aggregate counter.
  - Right: Mockup of the exported clinical PDF summary document generated via `fpdf2`.
- **Slide Content:**
  - **Human-in-the-Loop Feedback Engine:**
    - Interactive thumbs-up (👍) and thumbs-down (👎) buttons rendered under every assistant turn.
    - Stored in `st.session_state["feedback"]` with exact turn index and millisecond timestamps.
    - Sidebar displays real-time aggregate score: `👍 X Positive | 👎 Y Negative`.
  - **Automated Clinical Session PDF Export (`utils/report_exporter.py`):**
    - Built using the high-performance `fpdf2` document library.
    - One-click sidebar download: Generates a timestamped clinical report containing the full conversation history, retrieved NIH citations, and mandatory medical disclaimers.
    - **Real-World Impact:** Enables patients to bring a clean, structured printout of their preliminary inquiry directly to their physician.
- **Speaker Script (Verbatim):**
  > "To ensure clinical accountability and usability, the 80% milestone introduces two major interactive components: a human feedback loop and automated clinical PDF exporting. After every response, users can submit thumbs up or down ratings, which are tracked in the sidebar to provide real-time reinforcement telemetry. Additionally, patients can click 'Export PDF Report' to instantly generate a professionally formatted clinical document containing the full Q&A transcript, cited NIH sources, and timestamped disclaimers. This empowers patients to bridge the digital consultation with their real-world physician."

---

## Slide 10: 80% Milestone: Dynamic Suggestions & Analytics Dashboard
- **Target Timing:** 7:30 - 8:20 (50 seconds)
- **Slide Title:** 80% Implementation: Contextual Suggestions & Observability
- **Visual Design:** 
  - Top: 3 clickable suggestion pills beneath an assistant message.
  - Bottom: Screenshot of the new `[ 📊 Analytics ]` Dashboard tab showing charts and latency cards.
- **Slide Content:**
  - **Dynamic Contextual Query Suggestions:**
    - Generates 3 intelligent follow-up question pills after each response using a lightweight prompt.
    - Clicking any pill immediately executes the query through the full pipeline without re-typing.
  - **In-App Observability Dashboard (`[ 📊 Analytics ]` Tab):**
    - **Session KPIs:** Total queries processed, mean end-to-end latency, emergency triage trigger rate.
    - **Modality Breakdown:** Interactive bar chart visualizing the distribution across Text, Voice, Image, and Multimodal queries.
    - **Retriever Health:** Tracks mean FAISS semantic similarity, BM25 lexical scores, and fused RRF values.
    - **Topic Intelligence:** Frequency histogram of retrieved medical topics across the consultation.
- **Speaker Script (Verbatim):**
  > "Patients frequently feel overwhelmed and do not know what questions they should ask next. Our system dynamically predicts their likely next steps, rendering three clickable follow-up suggestion pills beneath the response. In addition, for administrative review and clinical evaluation, we built a dedicated Analytics Dashboard tab. It provides real-time observability over system latency, modality breakdown, retriever health, and the most common medical topics queried during the session. We also added a 'New Session' control that purges conversation history and telemetry to protect user privacy."

---

## Slide 11: Quantitative Validation & Automated Test Suite Health
- **Target Timing:** 8:20 - 9:05 (45 seconds)
- **Slide Title:** Empirical Verification: 100% Passing Automated Tests
- **Visual Design:** 
  - Left: Terminal execution report showing `16 passed in 134s`.
  - Right: Comprehensive Milestone Progress Comparison Table (50% vs. 80%).
- **Slide Content:**
| Component / Capability | 50% Milestone State | 80% Milestone State (TODAY) |
| :--- | :--- | :--- |
| **Automated Test Suite** | 8 Unit Tests Passing | **16/16 Unit & Integration Tests Passing (100%)** |
| **Medical Knowledge Base** | Synthetic Mock Data | **15,000 Real MedQuAD NIH Records Indexed** |
| **Conversational Context** | 0 Turns (Stateless) | **6-Turn Sliding Window (≤3,000 Chars)** |
| **Confidence Scoring** | Uncalibrated Raw Score | **Calibrated Tiers (High / Medium / Low Badges)** |
| **Human Feedback** | None | **Interactive 👍/👎 with Sidebar Counter** |
| **Clinical Session Export** | None | **Automated PDF Export Engine (`fpdf2`)** |
| **Next-Step Guidance** | Manual Typing Only | **Dynamic 3-Question Suggestion Pills** |
| **System Observability** | Terminal Logs Only | **Live In-App Analytics & Telemetry Tab** |
- **Speaker Script (Verbatim):**
  > "Every claim in our system is backed by automated software testing. Our full test suite of 16 comprehensive unit and integration tests passes with zero errors, verifying chunking integrity, FAISS vector search, BM25 keyword matching, multimodal fusion, Whisper audio handling, and safety triage recall. As the comparison table demonstrates, between our 50% milestone and today's 80% milestone, we replaced mock data with 15,000 real NIH records, added stateful memory, confidence scoring, PDF generation, user feedback, dynamic follow-up suggestions, and full session analytics."

---

## Slide 12: Roadmap to 100% Final Completion
- **Target Timing:** 9:05 - 9:35 (30 seconds)
- **Slide Title:** The Final 20%: Roadmap to 100% Project Delivery
- **Visual Design:** 4-box milestone completion roadmap leading to the final release.
- **Slide Content:**
  - **1. Multi-Agent Clinical Critic Layer (Verification Agent):**
    - Adding a secondary LLM verification agent to cross-examine synthesized responses sentence-by-sentence against retrieved source chunks to mathematically guarantee zero hallucination.
  - **2. Full Corpus Scaling:**
    - Expanding from 15,000 chunks to all **216,102 MedQuAD records** with distributed vector indexing.
  - **3. Electronic Health Record (EHR) / FHIR Compliance:**
    - Formatting session export summaries as standardized **HL7/FHIR DiagnosticReport** JSON resources.
  - **4. Production Dockerization:**
    - Full containerized deployment with GPU-accelerated Whisper and CUDA FAISS inference.
- **Speaker Script (Verbatim):**
  > "To take this project from 80% to 100% completion, our final milestone will deliver four capabilities: first, an automated clinical critic agent that cross-verifies every generated sentence against raw context chunks; second, scaling our index to the complete 216,000 MedQuAD corpus; third, exporting sessions into standardized HL7/FHIR formats for direct Electronic Health Record integration; and finally, production Docker containerization with GPU acceleration."

---

## Slide 13: Summary, Live Demonstration & Evaluator Q&A
- **Target Timing:** 9:35 - 10:00+ (25+ seconds / Demo & Questions)
- **Slide Title:** Project Summary & Demonstration Showcase
- **Visual Design:** High-impact conclusion slide with three summary achievement pills and a live demonstration prompt.
- **Summary Takeaways:**
  - **Grounded & Reliable:** Grounded in 15,000 NIH records via FAISS + BM25 hybrid search.
  - **Multimodal & Accessible:** Voice (Whisper), Image (Vision), and Text across all 6 routes.
  - **Safe & Production-Ready:** Deterministic safety triage, 6-turn memory, feedback loop, PDF export, and live analytics.
- **Live Demo Checklist (Ready for Examiner):**
  1. *Text/Voice Query Execution* ➔ Showcase **Confidence Badge** and **Evidence Inspector**.
  2. *Follow-Up Context* ➔ Demonstrate **6-Turn Sliding Memory** resolving references.
  3. *Interactive Features* ➔ Click a **Suggestion Pill**, rate with **👍 Button**, and view **Sidebar Stats**.
  4. *Observability & Export* ➔ Inspect the **Analytics Tab** and download the **Clinical PDF Report**.
- **Speaker Script (Verbatim):**
  > "In summary, our 80% milestone delivers a reliable, multimodal, and safe medical information assistant grounded in authentic clinical literature. We have bridged the gap between cutting-edge AI research and practical clinical utility. Thank you for your time and evaluation. I would now like to invite you to our live demonstration and answer any questions you may have."
