import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env if present
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "indexes"

# Create directories if they do not exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)

# API Keys & Models
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local")  # 'local' or 'google'
LOCAL_EMBEDDING_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# RAG Hyperparameters
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
TOP_K_DENSE = int(os.getenv("TOP_K_DENSE", 5))
TOP_K_SPARSE = int(os.getenv("TOP_K_SPARSE", 5))
TOP_K_HYBRID = int(os.getenv("TOP_K_HYBRID", 3))
RRF_K = int(os.getenv("RRF_K", 60))
RRF_ALPHA = float(os.getenv("RRF_ALPHA", 0.5))

# Index file paths
FAISS_INDEX_PATH = INDEX_DIR / "faiss_index.bin"
CHUNKS_METADATA_PATH = INDEX_DIR / "chunks_metadata.pkl"
BM25_INDEX_PATH = INDEX_DIR / "bm25_index.pkl"
PROCESSED_JSON_PATH = PROCESSED_DATA_DIR / "medical_chunks.json"
