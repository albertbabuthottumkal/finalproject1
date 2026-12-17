import pytest
from voice.transcriber import VoiceTranscriber

def test_voice_empty_input():
    transcriber = VoiceTranscriber()
    res = transcriber.transcribe(None)
    assert res.status == "empty"
    assert res.transcript == ""

def test_voice_bytes_fallback():
    transcriber = VoiceTranscriber()
    dummy_bytes = b"RIFF....WAVEfmt ...."
    res = transcriber.transcribe(dummy_bytes)
    assert res.status in ["success", "error"]
    assert res.error_info is not None or len(res.transcript) > 0
