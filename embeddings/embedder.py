from typing import List
import numpy as np
from config.settings import EMBEDDING_PROVIDER, GEMINI_API_KEY, LOCAL_EMBEDDING_MODEL
from utils.logging import get_logger

logger = get_logger(__name__)

class MedicalEmbedder:
    """
    Modular embedding manager supporting:
    1. Local HuggingFace sentence-transformers (default: all-MiniLM-L6-v2)
    2. Google Generative AI embeddings (via google.genai or langchain)
    """

    def __init__(self, provider: str = EMBEDDING_PROVIDER):
        self.provider = provider.lower()
        self._local_model = None
        self._google_client = None
        self._dimension = None

        if self.provider == "google" and GEMINI_API_KEY:
            try:
                from google import genai
                self._google_client = genai.Client(api_key=GEMINI_API_KEY)
                self.provider = "google"
                self._dimension = 768
                logger.info("Initialized Google Generative AI Embedder.")
            except Exception as e:
                logger.warning(f"Failed to initialize Google Embedder: {e}. Falling back to local SentenceTransformers.")
                self.provider = "local"
        else:
            self.provider = "local"

        if self.provider == "local":
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"Loading local SentenceTransformer embedding model: {LOCAL_EMBEDDING_MODEL}")
                self._local_model = SentenceTransformer(LOCAL_EMBEDDING_MODEL)
                self._dimension = self._local_model.get_embedding_dimension()
                logger.info(f"Local embedder loaded successfully. Vector dimension: {self._dimension}")
            except Exception as e:
                logger.error(f"Failed to load local SentenceTransformer: {e}")
                raise RuntimeError(f"Embedding model initialization failed: {e}")

    def embed_text(self, text: str) -> List[float]:
        """Embeds a single query string into a vector."""
        if not text:
            return [0.0] * self.get_dimension()
            
        if self.provider == "google" and self._google_client:
            try:
                res = self._google_client.models.embed_content(
                    model="text-embedding-004",
                    contents=text
                )
                return res.embedding.values
            except Exception as e:
                logger.warning(f"Google embedding call failed: {e}. Falling back to local model.")
                return self._embed_local([text])[0]
        else:
            return self._embed_local([text])[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embeds a batch of document texts into a list of vectors."""
        if not texts:
            return []

        if self.provider == "google" and self._google_client:
            try:
                res = self._google_client.models.embed_content(
                    model="text-embedding-004",
                    contents=texts
                )
                return [e.values for e in res.embeddings]
            except Exception as e:
                logger.warning(f"Google batch embedding failed: {e}. Using local model.")
                return self._embed_local(texts)
        else:
            return self._embed_local(texts)

    def _embed_local(self, texts: List[str]) -> List[List[float]]:
        """Internal helper for local sentence transformers embedding."""
        if self._local_model is None:
            from sentence_transformers import SentenceTransformer
            self._local_model = SentenceTransformer(LOCAL_EMBEDDING_MODEL)
        embeddings = self._local_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return embeddings.tolist()

    def get_dimension(self) -> int:
        """Returns the embedding vector dimensionality."""
        return self._dimension or 384
