import re
from typing import List

def clean_text(text: str) -> str:
    """Normalizes whitespace, removes redundant characters, retains punctuation relevant to medical specs."""
    if not text:
        return ""
    # Normalize unicode / multiple spaces
    text = re.sub(r'\r\n|\r', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def tokenize_medical_text(text: str) -> List[str]:
    """
    Tokenizer optimized for medical texts, BM25 indexing, and search queries.
    Preserves medical hyphenated terms (e.g. anti-inflammatory, co-amoxiclav) and medical abbreviations.
    """
    if not text:
        return []
    
    lowered = text.lower()
    # Replace non-alphanumeric except hyphen and spaces
    cleaned = re.sub(r'[^a-z0-9\-\s]', ' ', lowered)
    
    tokens = [t.strip('-') for t in cleaned.split() if len(t.strip('-')) > 1]
    
    # Common English stop words in medical search (optional basic list)
    stopwords = {
        "a", "about", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "he", "in", "is", "it", "its", "of", "on", "or", "that", "the",
        "to", "was", "were", "will", "with", "can", "should", "what", "how", "do"
    }
    
    filtered_tokens = [t for t in tokens if t not in stopwords]
    return filtered_tokens if filtered_tokens else tokens
