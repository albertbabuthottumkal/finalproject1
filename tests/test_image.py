import pytest
from PIL import Image
from image.interpreter import ImageInterpreter

def test_image_interpreter_null_input():
    interpreter = ImageInterpreter()
    res = interpreter.interpret_image(None)
    assert res.status == "error"
    assert "No image provided" in res.uncertainty

def test_image_interpreter_pil_fallback():
    interpreter = ImageInterpreter()
    img = Image.new('RGB', (100, 100), color='red')
    res = interpreter.interpret_image(img)
    assert res.status == "success"
    assert len(res.observations) > 0
    assert len(res.query_text) > 0
    assert res.uncertainty is not None
