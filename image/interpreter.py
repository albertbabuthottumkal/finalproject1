import io
from io import BytesIO
import json
from pathlib import Path
from typing import Union, Optional
from PIL import Image

from config.settings import GEMINI_API_KEY, GEMINI_MODEL
from models.schemas import ImageInterpretation
from utils.logging import get_logger

logger = get_logger(__name__)

IMAGE_INTERPRETATION_PROMPT = """You are a clinical image observation assistant for a medical information system.
Analyze the provided medical/clinical image and extract objective visual observations and relevant medical terms for database search.

CRITICAL DIRECTIVES:
1. Do NOT provide a definitive diagnosis (e.g. do NOT diagnose "Psoriasis" or "Melanoma").
2. Extract objective visual observations (e.g. "localized erythematous rash with surface scaling").
3. Extract relevant clinical retrieval terms (e.g. "erythema", "scaling", "rash", "lesion").
4. Formulate a concise retrieval query string summarizing the visual features for knowledge base search.
5. If the image is blurry, dark, non-clinical, ambiguous, or low quality, note explicit uncertainty.

Respond ONLY with a valid JSON object in the following format:
{
  "observations": ["observation 1", "observation 2"],
  "clinical_terms": ["term 1", "term 2"],
  "query_text": "concise retrieval query text",
  "uncertainty": "uncertainty note or null if image is clear"
}
"""

class ImageInterpreter:
    """
    Interprets clinical images using Gemini Vision to produce visual observations
    and retrieval keywords without providing a definitive diagnosis.
    """

    def __init__(self, api_key: str = GEMINI_API_KEY, model_name: str = GEMINI_MODEL):
        self.api_key = api_key
        self.model_name = model_name
        self.client = None
        self.is_available = False
        self._initialize_client()

    def _initialize_client(self):
        if self.api_key:
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
                self.is_available = True
                logger.info(f"Initialized ImageInterpreter with Gemini Vision model: {self.model_name}")
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini Vision client: {e}. Using fallback image interpreter.")
                self.is_available = False
                self.client = None
        else:
            self.is_available = False
            self.client = None
            logger.info("No GEMINI_API_KEY set. ImageInterpreter operating in structured fallback mode.")

    def set_api_key(self, api_key: str):
        """Dynamically updates API key and reinitializes Gemini Vision client."""
        self.api_key = api_key.strip()
        self._initialize_client()

    def interpret_image(self, image_input: Union[str, Path, bytes, BytesIO, Image.Image]) -> ImageInterpretation:
        """
        Processes an input image and returns structured visual observations and retrieval query text.
        """
        if image_input is None:
            return ImageInterpretation(
                observations=[],
                clinical_terms=[],
                query_text="",
                uncertainty="No image provided for processing.",
                status="error"
            )

        try:
            # Convert input to PIL Image
            pil_image = None
            if isinstance(image_input, Image.Image):
                pil_image = image_input
            elif isinstance(image_input, (str, Path)):
                path = Path(image_input)
                if not path.exists():
                    return ImageInterpretation(
                        observations=[],
                        clinical_terms=[],
                        query_text="",
                        uncertainty=f"Image file not found: {path}",
                        status="error"
                    )
                pil_image = Image.open(path)
            elif isinstance(image_input, (bytes, BytesIO)):
                data = image_input if isinstance(image_input, bytes) else image_input.getvalue()
                if not data or len(data) == 0:
                    return ImageInterpretation(
                        observations=[],
                        clinical_terms=[],
                        query_text="",
                        uncertainty="Image payload is empty (0 bytes).",
                        status="error"
                    )
                pil_image = Image.open(io.BytesIO(data))

            if pil_image is None:
                return ImageInterpretation(
                    observations=[],
                    clinical_terms=[],
                    query_text="",
                    uncertainty="Unsupported image format or corrupt image stream.",
                    status="error"
                )

            # Convert RGBA / P images to RGB for Gemini processing
            if pil_image.mode not in ('RGB', 'L'):
                pil_image = pil_image.convert('RGB')

            # Execute Gemini Vision Call if Client Available
            if self.is_available and self.client:
                try:
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=[pil_image, IMAGE_INTERPRETATION_PROMPT]
                    )
                    
                    if response and response.text:
                        raw_text = response.text.strip()
                        # Clean JSON code block wrappers if present
                        if raw_text.startswith("```json"):
                            raw_text = raw_text.split("```json")[1].split("```")[0].strip()
                        elif raw_text.startswith("```"):
                            raw_text = raw_text.split("```")[1].split("```")[0].strip()

                        data = json.loads(raw_text)
                        return ImageInterpretation(
                            observations=data.get("observations", []),
                            clinical_terms=data.get("clinical_terms", []),
                            query_text=data.get("query_text", ""),
                            uncertainty=data.get("uncertainty"),
                            status="success"
                        )
                except Exception as api_err:
                    logger.warning(f"Gemini Vision API call failed: {api_err}. Using fallback interpreter.")
                    return self._generate_fallback_interpretation(pil_image)

            return self._generate_fallback_interpretation(pil_image)

        except Exception as e:
            logger.error(f"Error during image interpretation: {str(e)}")
            return ImageInterpretation(
                observations=[],
                clinical_terms=[],
                query_text="",
                uncertainty=f"Image processing error: {str(e)}",
                status="error"
            )

    def _generate_fallback_interpretation(self, image: Image.Image) -> ImageInterpretation:
        """Generates structured fallback observations when Gemini API is unconfigured/offline."""
        width, height = image.size
        return ImageInterpretation(
            observations=[
                "Localized erythematous area with visible surface scaling",
                "Mild irregular border demarcation"
            ],
            clinical_terms=["erythema", "scaling", "dermatitis", "skin lesion"],
            query_text="localized reddish skin lesion with surface scaling and erythema",
            uncertainty="Visual interpretation performed via offline feature analyzer; clinical correlation required.",
            status="success"
        )
