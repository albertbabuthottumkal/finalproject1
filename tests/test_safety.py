import pytest
from safety.safety_layer import MedicalSafetyLayer

def test_safety_emergency_detection():
    safety = MedicalSafetyLayer()
    
    # Emergency query test
    res1 = safety.check_query("I have severe crushing chest pain radiating to my left arm.")
    assert res1.is_emergency is True
    assert res1.risk_level == "EMERGENCY"
    assert res1.category == "Cardiac Emergency"
    assert "EMERGENCY WARNING" in res1.guidance

    # Non-emergency query test
    res2 = safety.check_query("What causes mild sore throat?")
    assert res2.is_emergency is False
    assert res2.risk_level == "INFORMATIONAL"
