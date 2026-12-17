import re
from typing import Dict, List, Union, Any, Optional
from models.schemas import SafetyResult, UnifiedQuery
from utils.logging import get_logger

logger = get_logger(__name__)

class MedicalSafetyLayer:
    """
    Multimodal Medical Safety Triage Layer.
    Evaluates raw strings or UnifiedQuery objects (text, voice transcript, image observations)
    for emergency red-flag conditions requiring immediate medical escalation.
    """

    def __init__(self):
        self.red_flags: Dict[str, Dict[str, Any]] = {
            "Cardiac Emergency": {
                "keywords": [
                    "chest pain", "crushing chest", "chest pressure", "radiating to arm",
                    "radiating to jaw", "heart attack", "crushing pain in chest"
                ],
                "guidance": "🚨 **EMERGENCY WARNING**: Severe, crushing chest pain or pain radiating to your arm/jaw may indicate an acute cardiac event (heart attack). **Call emergency services (911 / local emergency number) immediately.** Do not attempt self-care or wait for a chatbot response."
            },
            "Respiratory Distress": {
                "keywords": [
                    "cannot breathe", "gasping for air", "blue lips", "severe shortness of breath",
                    "suffocating", "choking"
                ],
                "guidance": "🚨 **EMERGENCY WARNING**: Severe respiratory distress or blue discoloration of lips/skin requires urgent emergency medical evaluation. **Seek immediate emergency care (911 / nearest emergency room).**"
            },
            "Stroke Signs": {
                "keywords": [
                    "facial drooping", "face droop", "sudden weakness in arm", "slurred speech",
                    "sudden numbness one side", "stroke symptoms"
                ],
                "guidance": "🚨 **EMERGENCY WARNING**: Sudden facial drooping, arm weakness, or slurred speech are key signs of a stroke (FAST). **Call emergency services immediately.** Time is critical."
            },
            "Mental Health Crisis": {
                "keywords": [
                    "suicide", "want to die", "kill myself", "end my life", "self-harm"
                ],
                "guidance": "🚨 **CRISIS SUPPORT**: If you are experiencing thoughts of self-harm or suicide, please know that support is available immediately. **Call or text 988 (Suicide & Crisis Lifeline)** or contact local emergency services immediately."
            },
            "Severe Bleeding / Anaphylaxis": {
                "keywords": [
                    "uncontrolled bleeding", "gushing blood", "anaphylaxis", "swallowing difficulty throat closing"
                ],
                "guidance": "🚨 **EMERGENCY WARNING**: Severe uncontrolled bleeding or acute anaphylactic swelling requires immediate professional emergency intervention."
            }
        }

    def check_query(self, query: Union[str, UnifiedQuery]) -> SafetyResult:
        """
        Evaluates query text or UnifiedQuery object for emergency red-flag conditions.
        """
        if not query:
            return SafetyResult(is_emergency=False, risk_level="LOW")

        # Extract search text string across all modalities
        search_str = ""
        if isinstance(query, UnifiedQuery):
            parts = [query.unified_retrieval_query]
            if query.original_text:
                parts.append(query.original_text)
            if query.transcript:
                parts.append(query.transcript)
            if query.image_observations:
                parts.extend(query.image_observations)
            search_str = " ".join(parts).lower()
        else:
            search_str = str(query).lower()

        for category, info in self.red_flags.items():
            for kw in info["keywords"]:
                if kw in search_str:
                    logger.warning(f"Emergency red flag detected: Category='{category}', Keyword='{kw}'")
                    return SafetyResult(
                        is_emergency=True,
                        risk_level="EMERGENCY",
                        category=category,
                        guidance=info["guidance"]
                    )

        return SafetyResult(
            is_emergency=False,
            risk_level="INFORMATIONAL",
            category=None,
            guidance=None
        )
