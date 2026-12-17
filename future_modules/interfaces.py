from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

class ImageProcessingModule(ABC):
    """Placeholder interface for Future Module 1: Multimodal Medical Image Diagnosis."""
    @abstractmethod
    def process_image(self, image_path: str) -> Dict[str, Any]:
        pass

class VoiceTranscriptionModule(ABC):
    """Placeholder interface for Future Module 2: Whisper Voice Input."""
    @abstractmethod
    def transcribe_audio(self, audio_file_path: str) -> str:
        pass

class TriageAgentInterface(ABC):
    """Placeholder interface for Future Module 3: Triage Agent."""
    @abstractmethod
    def evaluate_urgency(self, query: str, context: Optional[Dict] = None) -> Dict[str, Any]:
        pass

class RetrievalAgentInterface(ABC):
    """Placeholder interface for Future Module 4: Agentic Retrieval Planner."""
    @abstractmethod
    def plan_retrieval(self, query: str) -> List[str]:
        pass

class SafetyComplianceAgentInterface(ABC):
    """Placeholder interface for Future Module 5: Safety & Compliance Agent."""
    @abstractmethod
    def audit_response(self, response_text: str) -> bool:
        pass

class CrossEncoderRerankerInterface(ABC):
    """Placeholder interface for Future Module 6: Cross-Encoder Re-ranker."""
    @abstractmethod
    def rerank(self, query: str, candidates: List[Any]) -> List[Any]:
        pass

class MultimodalQueryFusionInterface(ABC):
    """Placeholder interface for Future Module 7: Multimodal Query Fusion."""
    @abstractmethod
    def fuse_inputs(self, text: str, image_features: Optional[Any], audio_text: Optional[str]) -> str:
        pass
