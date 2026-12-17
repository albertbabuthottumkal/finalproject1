import json
from models.schemas import ChatMessage
from utils.report_exporter import export_conversation_fhir


def test_export_conversation_fhir_structure():
    msgs = [
        ChatMessage(role="user", content="What causes migraines?"),
        ChatMessage(role="assistant", content="Migraines involve nerve and blood vessel changes."),
    ]
    raw_json = export_conversation_fhir(msgs)
    bundle = json.loads(raw_json)

    assert bundle["resourceType"] == "Bundle"
    assert bundle["type"] == "document"
    assert len(bundle["entry"]) == 3  # 1 DiagnosticReport + 2 Communication

    report = bundle["entry"][0]["resource"]
    assert report["resourceType"] == "DiagnosticReport"
    assert report["status"] == "preliminary"
    assert "Migraines involve" in report["conclusion"]

    comm1 = bundle["entry"][1]["resource"]
    assert comm1["resourceType"] == "Communication"
    assert comm1["sender"]["display"] == "Patient"
