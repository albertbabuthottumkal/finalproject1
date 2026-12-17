import pytest
from ingestion.cleaner import TextCleaner

def test_cleaner_normalizes_whitespace():
    cleaner = TextCleaner()
    raw = "Influenza,   commonly known  as the flu.\r\n\r\nSymptoms include fever."
    cleaned = cleaner.clean(raw)
    assert "  " not in cleaned
    assert "\r" not in cleaned
    assert "Influenza, commonly known as the flu." in cleaned

def test_cleaner_empty_string():
    cleaner = TextCleaner()
    assert cleaner.clean("") == ""
