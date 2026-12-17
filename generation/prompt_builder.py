from typing import List, Optional, Union
from models.schemas import HybridSearchResult, ChatMessage, UnifiedQuery

SYSTEM_INSTRUCTION = """You are an AI Medical Information Assistant for preliminary healthcare guidance.
Your primary role is to provide accurate, grounded preliminary medical information based EXCLUSIVELY on the retrieved medical context provided.

STRICT BEHAVIORAL DIRECTIVES:
1. Primary Factual Grounding: Rely primarily on the provided RETRIEVED MEDICAL CONTEXT to answer the user's inquiry.
2. Factuality & Hallucination Prevention: Do NOT invent medical facts, clinical trials, or drug dosages not supported by medical knowledge.
3. Handle Information Gaps: If the retrieved context does not contain sufficient details to answer the user's inquiry, state clearly: "Based on the available medical evidence, I do not have complete information regarding this specific aspect."
4. Non-Diagnostic & Non-Prescriptive: Do NOT attempt a definitive clinical diagnosis or prescribe specific drug dosages.
5. Emphasize Professional Care: Always advise consulting a qualified healthcare provider for proper diagnosis and treatment plans.
6. Structured Response Format: Structure your response cleanly using markdown headings:
   - ### Summary & Overview
   - ### Relevant Medical Context & Findings
   - ### Recommended Next Steps & Considerations
7. No Chain-of-Thought Exposure: Do NOT expose internal reasoning or prompt scratchpads. Provide only the final structured user response.
"""

class MedicalPromptBuilder:
    """Constructs grounded medical prompts combining system instructions, multimodal inputs, retrieved context, and session history."""

    def build_prompt(
        self,
        query: Union[str, UnifiedQuery],
        retrieved_results: List[HybridSearchResult],
        history: Optional[List[ChatMessage]] = None
    ) -> str:
        """Formats the full prompt for the Gemini LLM."""
        
        # Format Query Details
        if isinstance(query, UnifiedQuery):
            modality_str = ", ".join([m.upper() for m in query.modalities_used])
            user_input_breakout = f"ACTIVE MODALITIES: {modality_str}\n"
            if query.original_text:
                user_input_breakout += f"• Typed Text: {query.original_text}\n"
            if query.transcript:
                user_input_breakout += f"• Voice Transcript: {query.transcript}\n"
            if query.image_observations:
                user_input_breakout += f"• Image Visual Observations: {'; '.join(query.image_observations)}\n"
            if query.uncertainty_warnings:
                user_input_breakout += f"• Observation Warnings: {'; '.join(query.uncertainty_warnings)}\n"
            
            user_query_str = f"{user_input_breakout}\nUNIFIED RETRIEVAL QUERY: {query.unified_retrieval_query}"
        else:
            user_query_str = f"USER QUERY: {str(query)}"

        # Format Context Blocks
        context_blocks = []
        for i, res in enumerate(retrieved_results, start=1):
            source_info = f"Document: {res.chunk.title} | Source: {res.chunk.source} | Topic: {res.chunk.topic}"
            block = f"[Source Candidate #{i}]\n{source_info}\nContent: {res.chunk.text}"
            context_blocks.append(block)
        
        context_str = "\n\n".join(context_blocks) if context_blocks else "No relevant medical context retrieved."

        # Format Conversation History (last 6 turns, capped at max_context_chars)
        max_context_chars = 3000
        history_str = ""
        if history:
            recent_turns = history[-6:]
            formatted_turns = []
            for msg in recent_turns:
                formatted_turns.append(f"{msg.role.upper()}: {msg.content}")
            raw_history = "\n".join(formatted_turns)
            # Trim to max_context_chars from the end to keep most recent turns
            if len(raw_history) > max_context_chars:
                raw_history = "...(truncated)...\n" + raw_history[-max_context_chars:]
            history_str = raw_history

        prompt = f"""RETRIEVED MEDICAL CONTEXT:
==========================
{context_str}

==========================
CONVERSATION HISTORY:
{history_str if history_str else "No prior context."}

==========================
MULTIMODAL USER INQUIRY:
{user_query_str}

==========================
INSTRUCTIONS:
Provide a clear, grounded, and helpful medical informational response adhering to all system directives. Do not fabricate facts. Include a reminder that this information is preliminary.
"""
        return prompt
