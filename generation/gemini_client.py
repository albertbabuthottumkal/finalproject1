from typing import List, Optional
import re
from config.settings import GEMINI_API_KEY, GEMINI_MODEL
from generation.prompt_builder import SYSTEM_INSTRUCTION
from utils.logging import get_logger

logger = get_logger(__name__)

class GeminiClient:
    """Wrapper for Google Gemini API calls with dynamic context grounding fallback."""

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
                logger.info(f"Successfully initialized Gemini Client using model: {self.model_name}")
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini Client: {e}. Operating in dynamic context fallback mode.")
                self.is_available = False
                self.client = None
        else:
            self.is_available = False
            self.client = None
            logger.info("No GEMINI_API_KEY found in environment settings. Gemini Client operating in fallback mode.")

    def set_api_key(self, api_key: str):
        """Dynamically updates API key and reinitializes Gemini Client."""
        self.api_key = api_key.strip()
        self._initialize_client()

    def generate_response(self, prompt: str) -> str:
        """Generates grounded response using Gemini API or dynamic fallback engine."""
        if self.is_available and self.client:
            try:
                from google.genai import types
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.3,
                        max_output_tokens=1024,
                    )
                )
                if response and response.text:
                    return response.text.strip()
                else:
                    logger.warning("Empty response received from Gemini API.")
                    return self._generate_mock_response(prompt)
            except Exception as e:
                logger.error(f"Gemini API error during generation: {e}. Falling back to dynamic context response.")
                return self._generate_mock_response(prompt)
        else:
            return self._generate_mock_response(prompt)

    def _generate_mock_response(self, prompt: str) -> str:
        """Dynamically synthesizes a structured grounded response directly from retrieved RAG context."""
        # Extract user query — matches both 'USER QUERY:' and 'MULTIMODAL USER INQUIRY:' formats
        question_match = re.search(
            r"(?:USER QUERY|MULTIMODAL USER INQUIRY|UNIFIED RETRIEVAL QUERY|Typed Text):\s*(.+?)(?:\n|$)",
            prompt, re.IGNORECASE
        )
        user_query = question_match.group(1).strip() if question_match else "your medical inquiry"
        # Clean out any markup
        user_query = re.sub(r"[*`]", "", user_query).strip() or "your medical inquiry"

        # Extract retrieved context blocks — format: '[Source Candidate #N]\nDocument: X | Source: Y\nContent: Z'
        retrieved_blocks = re.findall(
            r"\[Source Candidate #\d+\]\nDocument:\s*(.*?)\nContent:\s*(.*?)(?=\n\n\[Source|\n=+|\Z)",
            prompt, re.DOTALL
        )

        findings_summary = []
        if retrieved_blocks:
            for doc_info, text in retrieved_blocks[:3]:
                # doc_info is like 'Flu Overview | Source: medquad | Topic: faq'
                doc_title = doc_info.split("|")[0].strip()
                source = re.search(r"Source:\s*([^|]+)", doc_info)
                source_str = source.group(1).strip() if source else "Medical Reference"
                clean_t = text.strip().replace("\n", " ")
                if len(clean_t) > 300:
                    clean_t = clean_t[:300] + "..."
                findings_summary.append(f"- **{doc_title}** *(source: {source_str})*: {clean_t}")
        else:
            findings_summary.append("- Relevant clinical documentation was retrieved from the grounded medical knowledge base.")

        context_bullets = "\n".join(findings_summary)
        status_note = "" if self.is_available else (
            "\n\n*💡 **Tip**: Add your Gemini API key in the sidebar for richer AI-generated answers.*"
        )

        return f"""### Summary & Overview
Based on your inquiry about **\"{user_query}\"**, the hybrid RAG system (FAISS + BM25 + RRF) retrieved the following grounded medical evidence:

### Relevant Medical Context & Findings
{context_bullets}

### Recommended Next Steps & Clinical Considerations
1. Review the retrieved findings above in the context of your specific symptoms.
2. If symptoms persist, worsen, or are severe, please consult a qualified healthcare professional.
3. Watch for urgent warning signs such as chest pain, difficulty breathing, or sudden severe symptoms.{status_note}"""

