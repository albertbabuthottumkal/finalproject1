from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional

@dataclass
class Document:
    """Raw document structure."""
    id: str
    title: str
    content: str
    source: str
    topic: str
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Chunk:
    """Paragraph-aware document chunk with preserved metadata."""
    chunk_id: str
    doc_id: str
    title: str
    topic: str
    source: str
    text: str
    char_count: int
    word_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class RetrievalResult:
    """Individual retrieval candidate from FAISS or BM25."""
    chunk: Chunk
    score: float
    retrieval_type: str  # 'faiss' or 'bm25'
    rank: int

@dataclass
class HybridSearchResult:
    """Combined search candidate from hybrid RAG fusion."""
    chunk: Chunk
    fused_score: float
    faiss_rank: Optional[int] = None
    faiss_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    bm25_score: Optional[float] = None

@dataclass
class SafetyResult:
    """Result of medical safety triage check."""
    is_emergency: bool
    risk_level: str  # 'LOW', 'MODERATE', 'HIGH', 'EMERGENCY'
    category: Optional[str] = None
    guidance: Optional[str] = None

@dataclass
class TranscriptionResult:
    """Result of OpenAI Whisper voice transcription."""
    transcript: str
    language: str = "en"
    status: str = "success"  # 'success', 'empty', 'error'
    error_info: Optional[str] = None
    confidence: float = 1.0

@dataclass
class ImageInterpretation:
    """Structured observations extracted from clinical image via Gemini Vision."""
    observations: List[str] = field(default_factory=list)
    clinical_terms: List[str] = field(default_factory=list)
    query_text: str = ""
    uncertainty: Optional[str] = None
    status: str = "success"  # 'success', 'uncertain', 'error'

@dataclass
class UnifiedQuery:
    """Fused multimodal query passed to Safety Triage and Hybrid RAG."""
    unified_retrieval_query: str
    modalities_used: List[str] = field(default_factory=list)  # e.g. ['text', 'voice', 'image']
    original_text: Optional[str] = None
    transcript: Optional[str] = None
    image_observations: List[str] = field(default_factory=list)
    uncertainty_warnings: List[str] = field(default_factory=list)

@dataclass
class EvaluationResult:
    """Structured metric result for automated benchmark runner."""
    category: str  # 'retrieval', 'multimodal', 'safety'
    metric_name: str
    score: float
    details: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ChatMessage:
    """Structure for Streamlit session conversation history."""
    role: str  # 'user' or 'assistant'
    content: str
    retrieved_evidence: Optional[Dict[str, Any]] = None
    timing_metrics: Optional[Dict[str, float]] = None
    unified_query: Optional[UnifiedQuery] = None
    critic_audit: Optional[Dict[str, Any]] = None
