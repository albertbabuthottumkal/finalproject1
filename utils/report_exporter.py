"""PDF/Text and HL7 FHIR R4 report exporter for Medical RAG Chatbot sessions."""
import json
import uuid
from datetime import datetime, timezone
from typing import List
import unicodedata


def _sanitize_latin1(text: str) -> str:
    """
    Sanitizes Unicode text for FPDF's standard Latin-1 core fonts (Helvetica).
    Replaces common typography, emojis, arrows, and unencodable characters.
    """
    if not text:
        return ""

    replacements = {
        "\u2014": " - ",   # em dash
        "\u2013": " - ",   # en dash
        "\u2018": "'",     # left single quote
        "\u2019": "'",     # right single quote
        "\u201c": '"',     # left double quote
        "\u201d": '"',     # right double quote
        "\u2026": "...",   # ellipsis
        "\u2022": "*",     # bullet point
        "\u25aa": "*",     # black small square
        "\u25b6": ">",     # black right-pointing triangle
        "\u2794": "->",    # heavy wide-headed rightwards arrow
        "\u2192": "->",    # rightwards arrow
        "\u26a0": "[!]",   # warning sign
        "\ufe0f": "",      # variation selector
        "\U0001f44d": "[+1]", # thumbs up emoji
        "\U0001f44e": "[-1]", # thumbs down emoji
        "\U0001f3e5": "[Hospital]",
        "\U0001f4cb": "[Report]",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    # Normalize unicode to decompose accents if possible
    text = unicodedata.normalize("NFKD", text)

    # Encode to latin-1, replacing unsupported characters with '?' or spaces
    return text.encode("latin-1", errors="replace").decode("latin-1")


def export_conversation_pdf(messages: list) -> bytes:
    """
    Generates a PDF session report from conversation messages.

    Args:
        messages: List of ChatMessage objects from st.session_state["messages"].

    Returns:
        PDF as bytes, or plain-text bytes if fpdf2 is not installed or fails.
    """
    try:
        from fpdf import FPDF

        class _PDF(FPDF):
            def header(self):
                self.set_font("Helvetica", "B", 14)
                self.cell(0, 10, "Medical RAG Chatbot - Session Report", align="C", new_x="LMARGIN", new_y="NEXT")
                self.set_font("Helvetica", "", 9)
                self.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", align="C", new_x="LMARGIN", new_y="NEXT")
                self.ln(4)

            def footer(self):
                self.set_y(-18)
                self.set_font("Helvetica", "I", 8)
                disclaimer = (
                    "DISCLAIMER: This report is for preliminary informational guidance only. "
                    "It does not constitute definitive medical advice. Consult a qualified healthcare professional."
                )
                self.multi_cell(0, 4, disclaimer, align="C")

        pdf = _PDF()
        pdf.set_auto_page_break(auto=True, margin=22)
        pdf.add_page()

        # Title section
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, f"Session Messages ({len(messages)} total)", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

        for i, msg in enumerate(messages, start=1):
            role_label = "USER" if msg.role == "user" else "ASSISTANT"
            # Role header
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_fill_color(230, 240, 255) if msg.role == "user" else pdf.set_fill_color(240, 255, 240)
            pdf.cell(0, 7, f"[{i}] {role_label}", fill=True, new_x="LMARGIN", new_y="NEXT")

            # Content (truncated to 2000 chars)
            content = msg.content or ""
            if len(content) > 2000:
                content = content[:2000] + "... [truncated]"

            # Sanitize for Helvetica/Latin-1
            sanitized_content = _sanitize_latin1(content)

            pdf.set_font("Helvetica", "", 9)
            pdf.multi_cell(0, 5, sanitized_content)
            pdf.ln(3)

        return bytes(pdf.output())

    except Exception as e:
        # Graceful fallback to formatted UTF-8 plain text if FPDF raises an exception
        lines = [
            "Medical RAG Chatbot - Session Report",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 60,
            ""
        ]
        for i, msg in enumerate(messages, start=1):
            role_label = "USER" if msg.role == "user" else "ASSISTANT"
            content = (msg.content or "")[:2000]
            lines.append(f"[{i}] {role_label}")
            lines.append(content)
            lines.append("-" * 40)
        lines.append("")
        lines.append("DISCLAIMER: For informational purposes only. Not medical advice.")
        return "\n".join(lines).encode("utf-8")


def export_conversation_fhir(messages: list) -> str:
    """
    Exports conversation messages as an HL7 FHIR R4 Document Bundle JSON string
    containing a preliminary DiagnosticReport and Communication resources.
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    bundle_id = str(uuid.uuid4())
    report_id = str(uuid.uuid4())

    entries = []
    communication_refs = []
    assistant_summaries = []

    for idx, msg in enumerate(messages, start=1):
        comm_id = f"comm-{idx}"
        communication_refs.append({"reference": f"Communication/{comm_id}"})
        role = getattr(msg, "role", "user")
        content = getattr(msg, "content", "") or ""
        if role == "assistant":
            assistant_summaries.append(content[:1000])

        comm_resource = {
            "resourceType": "Communication",
            "id": comm_id,
            "status": "completed",
            "category": [{"text": "medical-rag-consultation"}],
            "sent": now_iso,
            "sender": {"display": "Patient" if role == "user" else "MediGrounded AI Assistant"},
            "payload": [{"contentString": content[:4000]}],
        }
        entries.append({"fullUrl": f"urn:uuid:{comm_id}", "resource": comm_resource})

    conclusion_text = (
        "\n\n---\n".join(assistant_summaries[-2:])
        if assistant_summaries
        else "Preliminary consultation transcript."
    )

    diagnostic_report = {
        "resourceType": "DiagnosticReport",
        "id": report_id,
        "status": "preliminary",
        "code": {
            "coding": [
                {
                    "system": "http://loinc.org",
                    "code": "11488-4",
                    "display": "Consult note",
                }
            ],
            "text": "MediGrounded AI Preliminary Healthcare Consultation",
        },
        "effectiveDateTime": now_iso,
        "issued": now_iso,
        "conclusion": conclusion_text[:4000],
        "extension": [
            {
                "url": "http://medigrounded.ai/fhir/StructureDefinition/supporting-communications",
                "valueInteger": len(communication_refs),
            }
        ],
    }

    bundle = {
        "resourceType": "Bundle",
        "id": bundle_id,
        "type": "document",
        "timestamp": now_iso,
        "entry": [{"fullUrl": f"urn:uuid:{report_id}", "resource": diagnostic_report}] + entries,
    }
    return json.dumps(bundle, indent=2)
