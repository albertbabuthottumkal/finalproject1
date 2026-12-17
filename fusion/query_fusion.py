from typing import Optional, List, Union
from models.schemas import TranscriptionResult, ImageInterpretation, UnifiedQuery
from utils.text_utils import clean_text
from utils.logging import get_logger

logger = get_logger(__name__)

class MultimodalQueryFusion:
    """
    Fuses typed text, voice transcriptions, and image observations into a single UnifiedQuery.
    Prepares the unified retrieval string for FAISS dense vector search and BM25 sparse keyword search.
    """

    def fuse_modalities(
        self,
        text: Optional[str] = None,
        transcript: Optional[Union[str, TranscriptionResult]] = None,
        image_interpretation: Optional[ImageInterpretation] = None
    ) -> UnifiedQuery:
        """
        Fuses multimodal inputs into a unified retrieval query.
        """
        modalities_used: List[str] = []
        query_parts: List[str] = []
        uncertainty_warnings: List[str] = []
        
        extracted_text = clean_text(text) if text else ""
        extracted_transcript = ""
        image_obs: List[str] = []

        # 1. Process Text Input
        if extracted_text:
            modalities_used.append("text")
            query_parts.append(extracted_text)

        # 2. Process Voice Transcript Input
        if transcript:
            if isinstance(transcript, TranscriptionResult):
                if transcript.status == "success" and transcript.transcript:
                    extracted_transcript = clean_text(transcript.transcript)
                    modalities_used.append("voice")
                    query_parts.append(extracted_transcript)
                elif transcript.error_info:
                    uncertainty_warnings.append(f"Voice Transcription Warning: {transcript.error_info}")
            elif isinstance(transcript, str) and transcript.strip():
                extracted_transcript = clean_text(transcript)
                modalities_used.append("voice")
                query_parts.append(extracted_transcript)

        # 3. Process Image Interpretation Input
        if image_interpretation:
            if image_interpretation.status == "success":
                modalities_used.append("image")
                image_obs = image_interpretation.observations
                
                # Append image query text or clinical terms
                if image_interpretation.query_text:
                    query_parts.append(image_interpretation.query_text)
                elif image_interpretation.clinical_terms:
                    query_parts.append(" ".join(image_interpretation.clinical_terms))
                
                if image_interpretation.uncertainty:
                    uncertainty_warnings.append(f"Image Observation Note: {image_interpretation.uncertainty}")
            elif image_interpretation.uncertainty:
                uncertainty_warnings.append(f"Image Warning: {image_interpretation.uncertainty}")

        # If no input was provided, set fallback default
        if not query_parts:
            unified_str = "general health inquiry"
            uncertainty_warnings.append("No active input modalities detected.")
        else:
            # Join parts and deduplicate redundant terms cleanly
            unified_str = " ".join(query_parts)
            unified_str = clean_text(unified_str)

        logger.info(f"Multimodal Fusion complete. Modalities: {modalities_used}. Unified Query: '{unified_str}'")

        return UnifiedQuery(
            unified_retrieval_query=unified_str,
            modalities_used=modalities_used if modalities_used else ["none"],
            original_text=extracted_text if extracted_text else None,
            transcript=extracted_transcript if extracted_transcript else None,
            image_observations=image_obs,
            uncertainty_warnings=uncertainty_warnings
        )
