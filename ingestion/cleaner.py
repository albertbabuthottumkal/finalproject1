import re
from utils.text_utils import clean_text

class TextCleaner:
    """Cleans and normalizes raw medical text documents prior to chunking."""
    
    def __init__(self):
        pass

    def clean(self, raw_text: str) -> str:
        """Applies cleaning transformations."""
        if not raw_text:
            return ""
        
        # Strip control characters
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', raw_text)
        # Normalize whitespace using utility
        text = clean_text(text)
        return text
