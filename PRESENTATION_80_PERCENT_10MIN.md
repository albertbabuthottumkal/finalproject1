# PROMPT FOR CLAUDE: Generate 10-Minute Technical Slide Deck (80% Implementation Milestone)

> **Instructions for Claude:**
> You are an expert AI software architect and keynote presentation designer. Convert this comprehensive blueprint into a complete, professional, 10-minute technical slide deck (available as PowerPoint-ready Marp Markdown, raw presentation slides, or presentation software code).
>
> **Timing & Delivery Guidelines:**
> - **Total Target Duration:** 10 Minutes (~9 to 11 minutes total, including 2-min live demo/Q&A).
> - **Deck Length:** Exactly 12 focused, high-impact slides (~45-60 seconds per slide).
> - **Slide Format Requirements:**
>   - **Slide Header & Time Budget**: e.g., `Slide 3: End-to-End System Architecture (0:45 - 1:45 | 60s)`.
>   - **Visual Layout Instructions**: Clear descriptions of layout (2-column split, diagrams, KPI cards, callout badges).
>   - **Key Slide Content**: Bulleted, crisp, mathematically and technically rigorous points.
>   - **Exact Speaker Script / Word-for-Word Notes**: Explicitly tell the speaker what to say to hit their timing smoothly.

---

## Slide 1: Title & Executive Introduction
- **Target Time:** 0:00 - 0:35 (35 seconds)
- **Title:** Multimodal Medical RAG Chatbot: 80% Implementation Milestone
- **Subtitle:** Context-Grounded Clinical Guidance with Hybrid Search, Conversational Memory & Observability
- **Presenter / Team:** [Your Name / Team]
- **Visual Design:**
  - Dark-mode clinical aesthetic (Deep Slate `#0F172A`, Medical Teal `#0D9488`, Signal Amber `#F59E0B`).
  - Hero visual: Three input badges (🎙️ Voice, 📷 Image, 💬 Text) converging into an AI neural engine.
- **Key Talking Points:**
  - Transition from experimental prototype (50%) to production-ready clinical assistant (80%).
  - Grounded against 15,000 real MedQuAD clinical QA documents.
  - Zero tolerance for hallucination and critical red-flag safety triage.
- **Speaker Script (Verbatim):**
  > "Good morning, everyone. Today I'm presenting the 80% implementation milestone of our Multimodal Medical RAG Chatbot. While general-purpose LLMs frequently hallucinate and lack multimodal clinical triage, our system combines OpenAI Whisper for voice, Gemini Vision for clinical image inspection, and dual-retrieval hybrid RAG over 15,000 MedQuAD clinical records. In this milestone, we have transformed our retrieval engine into a full clinical application with multi-turn memory, human-in-the-loop feedback, live analytics, and dynamic PDF reporting."

---

## Slide 2: Problem Statement & Milestone Progression
- **Target Time:** 0:35 - 1:25 (50 seconds)
- **Title:** Clinical Challenges & Project Evolution
- **Visual Design:** 
  - Left Column (40%): The Three Clinical AI Vulnerabilities (Hallucinations, Lexical Gaps, Triage Blindness).
  - Right Column (60%): Horizontal 4-Stage Milestone Stepper highlighting the **80% Current State**.
- **Slide Content:**
  - **The Core Problem:**
    - Standard LLMs cannot be trusted with dosages or rare disease definitions.
    - Pure vector search fails on precise clinical terminology (e.g., specific drug names vs. general symptoms).
    - Emergency symptoms require immediate deterministic triage, not generative deliberation.
  - **Milestone Stepper:**
    - **25% Baseline**: Clean text chunking, local SentenceTransformer embeddings, baseline FAISS index.
    - **50% Multimodal Core**: Whisper STT, Gemini Vision, 6 modality routes, FAISS + BM25 + RRF, Safety Layer.
    - **⭐ 80% Production UX & Analytics (TODAY)**: 6-turn sliding memory, calibrated confidence badges, feedback loop, dynamic query suggestions, PDF export, session analytics dashboard.
    - **100% Target**: EHR/FHIR integration and multi-agent clinical critic validation.
- **Speaker Script (Verbatim):**
  > "Why build this? Because standard AI models fail in medicine in three critical ways: they hallucinate facts, pure semantic search misses rare brand-name medications, and standard prompts fail to identify medical emergencies reliably. Our roadmap addressed this step by step. At 50%, we proved multimodal ingestion and hybrid retrieval. Today, at 80%, we have integrated full conversational memory, human feedback tracking, session observability, and confidence scoring, bringing us to a truly usable clinical assistant."

---

## Slide 3: End-to-End System Architecture (80% State)
- **Target Time:** 1:25 - 2:30 (65 seconds)
- **Title:** Full-Stack Multimodal RAG Architecture
- **Visual Design:** Full-width technical architectural pipeline flow diagram with color-coded stages.
- **Slide Diagram:**
  ```
  [User Inputs: Text 💬 | Voice (Whisper) 🎙️ | Image (Gemini Vision) 📷]
                                 │
                                 ▼
                   [Multimodal Query Fusion Engine]
                                 │
                                 ▼
             [Sliding Memory Window (6 Turns, ≤3,000 Chars)]
                                 │
                                 ▼
                  [Deterministic Safety Triage Gate]
                   ├── (Emergency Detected) ──► Immediate Red-Flag Warning
                   └── (Safe Inquiry)
                                 │
                                 ▼
                   [Dual Hybrid Retrieval Engine]
                   ├── Dense: FAISS (all-MiniLM-L6-v2) Top-5
                   └── Sparse: BM25 (Rank-BM25) Top-5
                                 │
                                 ▼
               [Reciprocal Rank Fusion (RRF) + Confidence Engine]
                                 │
                                 ▼
                 [Prompt Builder + Gemini 3.1 Flash-Lite]
                                 │
                                 ▼
               [Streamlit Production Interface (80% Suite)]
               ├── Evidence Inspector | Confidence Badges (High/Med/Low)
               ├── Interactive Feedback (👍/👎) | Query Suggestions
               └── PDF Report Generator | Live Analytics Dashboard
  ```
- **Architectural Highlights:**
  - Modularity: Decoupled speech, vision, retrieval, safety, and synthesis services.
  - Deterministic override: Safety checks execute prior to any vector or LLM compute.
- **Speaker Script (Verbatim):**
  > "Here is our 80% end-to-end architecture. Inquiries enter via typed text, audio recordings transcribed via Whisper, or clinical photos interpreted by Gemini Vision. The Multimodal Fusion Engine merges these signals and validates them against our sliding-window conversation history. Before any neural retrieval takes place, our Safety Triage Gate evaluates the query for life-threatening emergencies. Non-emergency queries simultaneously query both FAISS for semantic depth and BM25 for exact lexical matching. Reciprocal Rank Fusion synthesizes these pools, calculates a confidence score, and passes grounded context to Gemini 3.1 Flash-Lite for human-readable synthesis."

---

## Slide 4: Real Medical Corpus & Knowledge Representation
- **Target Time:** 2:30 - 3:15 (45 seconds)
- **Title:** MedQuAD Grounding & Hybrid Retrieval Mechanics
- **Visual Design:** 
  - Top: Data Scale Metrics Cards (216K Total QA, 15,000 Indexed, 384 Dimensions).
  - Bottom: Comparison Table between Dense FAISS and Sparse BM25 retrieval strengths.
- **Slide Content:**
  - **Corpus Ingestion:** Real medical knowledge derived from `Sagarika-Singh-99/medical-rag-corpus` (MedQuAD NIH medical Q&A).
  - **Chunking Pipeline:** Paragraph-aware chunking preserving question-answer coherence, source URLs, and topic taxonomy.
  - **Dense Search (FAISS):** `all-MiniLM-L6-v2` captures semantic intent (e.g., patient says 'spinning sensation' ➔ maps to 'vertigo / BPPV').
  - **Sparse Search (BM25):** `Rank-BM25` exact lexical matches for pharmaceutical brand names and specialized conditions (e.g., 'Metformin', 'Alopecia Areata').
  - **RRF Math:**
    $$\text{Score}_{\text{RRF}}(d) = \frac{\alpha}{k + \text{Rank}_{\text{dense}}(d)} + \frac{1 - \alpha}{k + \text{Rank}_{\text{sparse}}(d)} \quad (k=60, \alpha=0.5)$$
- **Speaker Script (Verbatim):**
  > "A RAG system is only as good as its data. We abandoned mock datasets and ingested 15,000 clinical Q&A chunks from the MedQuAD corpus, indexed with sentence-transformers. Dense vector search alone fails when patients use exact medication names or uncommon clinical terms, while keyword search fails on descriptive symptoms. By combining FAISS and BM25 through Reciprocal Rank Fusion, we ensure that whether a patient asks about 'dizziness after standing' or a specific drug dosage, the most authoritative NIH document is retrieved."

---

## Slide 5: Multimodal Modality Routes (All 6 Pathways)
- **Target Time:** 3:15 - 4:00 (45 seconds)
- **Title:** Comprehensive Multimodal Ingestion Matrix
- **Visual Design:** A clean 6-row matrix table with icons, pipeline components, and sample clinical scenarios.
- **Slide Content:**
| Route ID | Modality | Processing Core | Clinical Use Case Example |
| :--- | :--- | :--- | :--- |
| **R1** | `Text Only` | Text Cleaner ➔ Safety ➔ RAG | Direct typed symptom or medication query |
| **R2** | `Voice Only` | Whisper STT ➔ Fusion ➔ RAG | Elderly or mobility-impaired patient speaking symptoms |
| **R3** | `Image Only` | Gemini Vision ➔ Features ➔ RAG | Patient uploads skin lesion or rash photograph |
| **R4** | `Text + Image` | Text + Vision Fusion ➔ RAG | "This rash appeared 2 days ago" + Arm lesion photo |
| **R5** | `Voice + Image` | Audio Transcript + Vision ➔ RAG | Dictating pain level while uploading surgical scar |
| **R6** | `Full Multimodal` | Text + Audio + Vision ➔ Unified | Complete triage: typed timeline, voice description & photo |
- **Safety Protocol:** Visual ambiguity, blur, and lighting warnings are extracted explicitly to avoid false certainty.
- **Speaker Script (Verbatim):**
  > "Healthcare is inherently multimodal. Patients don't just type questions—they speak when in distress, or share photos of dermatological symptoms. Our engine implements all 6 modality routes natively. In Route 4 or 6, for instance, a patient can type a symptom timeline, describe their discomfort via voice, and attach a photo. Our fusion engine extracts visual features, merges them with the audio transcript, and forms a unified clinical query with uncertainty warnings explicitly documented."

---

## Slide 6: Conversational Memory & Dynamic Query Suggestions
- **Target Time:** 4:00 - 4:50 (50 seconds)
- **Title:** Conversational Intelligence: Memory & Next Steps
- **Visual Design:** Split Screen:
  - Left: Memory sliding window diagram showing 6-turn buffer with 3,000-character cap.
  - Right: Chat UI mockup showing assistant answer followed by 3 dynamic follow-up button pills.
- **Slide Content:**
  - **Sliding-Window Memory Architecture:**
    - Expands contextual continuity to the last **6 dialogue turns**.
    - **Safety Token Constraint:** 3,000-character buffer limit prevents context-window bloat while retaining critical early context.
    - Preserves clinical continuity (e.g., User: "What causes it?" ➔ Model knows "it" refers to vertigo discussed 2 turns ago).
  - **Contextual Query Suggestions:**
    - LLM dynamically predicts the patient's next clinical questions.
    - Generates 3 clickable follow-up pills (e.g., "What are non-medical treatments?", "When should I see a doctor?").
    - One-click trigger automatically submits the suggestion into the RAG pipeline.
- **Speaker Script (Verbatim):**
  > "At the 80% mark, we solved the single-turn amnesia problem. In clinical conversations, follow-up questions are standard. We engineered a sliding-window memory buffer tracking the last 6 turns, bounded by a 3,000-character ceiling to guarantee deterministic prompt costs. Furthermore, patients often do not know what questions to ask next. Our engine automatically generates 3 contextual follow-up suggestions as interactive pills, allowing users to navigate clinical pathways with a single click."

---

## Slide 7: Retrieval Confidence Scoring & Calibration
- **Target Time:** 4:50 - 5:35 (45 seconds)
- **Title:** Calibrated Confidence & Evidence Transparency
- **Visual Design:** 
  - Left: Confidence Tier Gauge Cards (🟢 High, 🟡 Medium, 🔴 Low) with score thresholds.
  - Right: Screenshot of the interactive Evidence Inspector with candidate progress bars.
- **Slide Content:**
  - **RRF Confidence Metric:**
    - Evaluates the top candidate's fused RRF score against empirical corpus thresholds.
  - **Calibrated Visual Badges:**
    - 🟢 **High Confidence ($\text{Score} \ge 0.015$)**: Strong consensus between dense semantic and sparse keyword indices.
    - 🟡 **Medium Confidence ($0.008 \le \text{Score} < 0.015$)**: Partial alignment; adequate for general guidance.
    - 🔴 **Low Confidence ($\text{Score} < 0.008$)**: Weak document alignment; prompts user for symptom elaboration.
  - **Granular Evidence Inspection:**
    - Streamlit tabs show exact Fused, FAISS, and BM25 candidate ranks, scores, and source NIH document snippets.
- **Speaker Script (Verbatim):**
  > "In medical software, knowing when the AI is uncertain is as crucial as getting the right answer. We implemented a calibrated confidence scoring layer derived from reciprocal rank fusion distributions. If both FAISS and BM25 strongly agree on a candidate, the user sees a green 'High Confidence' badge. If coverage is sparse, a yellow or red badge warns the user. Doctors and patients can open the RAG Evidence Inspector to view the exact source texts, rankings, and individual similarity scores."

---

## Slide 8: User Feedback Loop & Clinical PDF Reporting
- **Target Time:** 5:35 - 6:25 (50 seconds)
- **Title:** Human-in-the-Loop Feedback & Exportable Reports
- **Visual Design:** 
  - Left: Interactive feedback widget (👍/👎) with sidebar aggregate counter.
  - Right: Sample Clinical PDF report layout showing header, chronological Q&A, and disclaimer footer.
- **Slide Content:**
  - **Human-in-the-Loop Feedback System:**
    - In-line 👍 (Helpful) and 👎 (Needs Clarification) buttons on all assistant outputs.
    - Stored in `st.session_state["feedback"]` with precise timestamps and query IDs.
    - Real-time aggregate telemetry displayed in the persistent sidebar.
  - **Automated Clinical Session PDF Export (`fpdf2`):**
    - One-click PDF generation via `utils/report_exporter.py`.
    - Formatted session report with timestamp, consultation Q&A transcript, retrieved citations, and mandatory clinical disclaimers.
    - Enables patients to download and take consultation notes directly to their primary care physician.
- **Speaker Script (Verbatim):**
  > "To build trust and enable continuous improvement, we added two vital features: an interactive feedback loop and clinical PDF exporting. Users can rate every single AI response with thumbs up or down, logging telemetry for model alignment. Even more importantly, patients can click 'Export PDF Report' to generate a downloadable document of their conversation with all retrieved NIH citations and clinical disclaimers, allowing them to bring a structured briefing to their real-world doctor."

---

## Slide 9: Observability & Session Analytics Dashboard
- **Target Time:** 6:25 - 7:15 (50 seconds)
- **Title:** Real-Time Telemetry & Observability Dashboard
- **Visual Design:** UI Dashboard mockup with 4 metric cards across top and 2 charts (Modality split bar chart + Top topics distribution).
- **Slide Content:**
  - **New `[ 📊 Analytics ]` UI Tab:**
    - **Operational KPIs:** Total queries processed, mean latency per turn, emergency triage rate.
    - **Modality Usage Telemetry:** Bar chart breakdown across Text, Voice, Image, and Multimodal routes.
    - **Retrieval Performance Health:** Real-time averages of FAISS semantic similarity, BM25 lexical score, and RRF fusion scores.
    - **Clinical Topic Intelligence:** Live frequency histogram tracking user query domains (e.g., Infectious Disease, Dermatology, Cardiology).
  - **Session Lifecycle Control:**
    - "🔄 New Session" button safely purges conversation history, feedback caches, and telemetry without browser refreshes.
- **Speaker Script (Verbatim):**
  > "For administrators and clinical evaluators, the 80% milestone introduces a dedicated Analytics Dashboard. Here, we track system telemetry in real time: average response latency across each pipeline stage, the distribution of input modalities, emergency trigger rates, and the health of our vector and keyword retrievers. We also aggregate the top clinical topics patients inquire about. When a consultation concludes, the 'New Session' control wipes session memory cleanly, preserving patient privacy."

---

## Slide 10: Deterministic Clinical Safety & Red-Flag Triage
- **Target Time:** 7:15 - 8:00 (45 seconds)
- **Title:** Clinical Safety Layer: Zero-Latency Emergency Override
- **Visual Design:** Split comparison:
  - Top: The 5 Red-Flag Emergency Diagnostic Categories.
  - Bottom: Contrast box showing standard RAG pipeline bypassed in favor of immediate emergency directive.
- **Slide Content:**
  - **Deterministic Emergency Guardrails:**
    - Operates *before* any hybrid retrieval or generative LLM invocation.
    - Scans unified queries across typed text, transcribed voice, and visual clinical tags.
  - **Critical Clinical Categories Screened:**
    1. **Cardiovascular Emergencies**: Crushing chest pain, radiating arm/jaw pain, suspected myocardial infarction.
    2. **Cerebrovascular / Stroke**: Facial drooping, arm weakness, slurred speech (FAST criteria).
    3. **Severe Respiratory Distress**: Inability to breathe, stridor, cyanosis.
    4. **Acute Trauma / Hemorrhage**: Uncontrolled bleeding, severe head injury.
    5. **Psychiatric Crisis**: Explicit self-harm or suicidal ideation.
  - **Immediate Triage Protocol:** 100% recall on emergency queries; outputs prominent emergency hotline directives (911/112).
- **Speaker Script (Verbatim):**
  > "Safety in medical AI is non-negotiable. Our system implements a deterministic Safety Triage Layer that intercepts queries before neural generation. If a user describes crushing chest pain, symptoms of a stroke, or severe bleeding—whether spoken, typed, or detected in visual cues—the system immediately bypasses retrieval and presents high-priority emergency guidance advising urgent physical care. In our test suite, this deterministic triage achieved 100% recall on critical benchmarks."

---

## Slide 11: Validation, Test Automation & Quantitative Metrics
- **Target Time:** 8:00 - 8:45 (45 seconds)
- **Title:** Test Suite Health & Performance Benchmarks
- **Visual Design:** 
  - Left: Terminal test pass badge (`16 passed in 134.00s`).
  - Right: Metrics summary table comparing 50% vs 80% milestones.
- **Slide Content:**
| Metric / Milestone Component | 50% Milestone State | 80% Milestone State |
| :--- | :--- | :--- |
| **Test Suite Coverage** | 8 Unit Tests Passing | **16/16 Unit & Integration Tests (100%)** |
| **Corpus Grounding** | Synthetic Mock Corpus | **15,000 MedQuAD NIH Clinical Chunks** |
| **Conversational Memory** | 0 Turns (Stateless) | **6 Turns (Sliding Buffer, ≤3,000 Chars)** |
| **Retrieval Confidence** | Uncalibrated Score | **Calibrated Tiers (High / Med / Low)** |
| **User Feedback Tracking** | None | **In-line 👍/👎 with Sidebar Telemetry** |
| **Session Export** | None | **Automated Clinical PDF Generator (`fpdf2`)** |
| **Follow-up Interaction** | Manual Typing Only | **Contextual 3-Question Suggestion Pills** |
| **System Observability** | Terminal Logs Only | **Interactive In-App Analytics Dashboard** |
- **Speaker Script (Verbatim):**
  > "We backed this implementation with strict test automation. Our entire test suite—spanning 16 unit and integration test suites covering chunking, FAISS, BM25, multimodal fusion, Whisper, and safety triage—passes with 100% green status. Comparing where we were at 50% to today: we have transitioned from mock records to 15,000 MedQuAD documents, added stateful 6-turn conversational memory, confidence scoring, dynamic suggestions, feedback tracking, and complete in-app telemetry."

---

## Slide 12: Roadmap to 100% & Conclusion
- **Target Time:** 8:45 - 9:30 (45 seconds)
- **Title:** Path to 100% Milestone & Conclusion
- **Visual Design:** 
  - Left: 4-Point Target Roadmap to 100% Completion.
  - Right: Key Takeaway Summary Card & Q&A / Live Demo invitation.
- **Slide Content:**
  - **Roadmap to 100% Final Delivery:**
    1. **Secondary Clinical Critic Agent**: Cross-evaluates Gemini answers directly against cited source sentences to enforce zero-hallucination guarantees.
    2. **Full Corpus Scale**: Ingesting the complete 216,000 MedQuAD chunk repository.
    3. **FHIR / EHR Interoperability**: Exporting consultation summaries formatted as standardized HL7/FHIR resources.
    4. **Containerization**: Full Docker deployment with GPU acceleration for Whisper and FAISS.
  - **Conclusion:**
    - Delivered a production-grade, multimodal, human-centric medical chatbot at 80% completion.
    - Robust, grounded, safe, and test-verified.
- **Speaker Script (Verbatim):**
  > "To reach 100% completion, our final phase will introduce an autonomous clinical critic agent to cross-verify claims against raw context sentences, scale to the full 216,000 MedQuAD corpus, and add FHIR-standard EHR export. In conclusion, our 80% milestone successfully bridges the gap between raw AI retrieval and safe, accessible, human-centric clinical assistance. Thank you for your time, and I welcome any questions as we transition to our live demonstration."

---

## Slide 13 (Bonus / Transition): Live Demonstration Cue & Q&A
- **Target Time:** 9:30 - 10:00+ (30-60 seconds)
- **Title:** Live Demonstration & Technical Q&A
- **Demo Script Checklist:**
  1. Demonstrate typed query with **Confidence Badge** and **RAG Evidence Inspector**.
  2. Demonstrate follow-up query showing **6-turn sliding memory** in action.
  3. Click a **Query Suggestion Pill** to showcase dynamic chaining.
  4. Submit a **👍 Feedback** rating and inspect the **Sidebar Counter**.
  5. Open the **`[ 📊 Analytics ]` Dashboard** to show live latency and topic charts.
  6. Click **📄 Export PDF Report** to show the generated clinical session document.
