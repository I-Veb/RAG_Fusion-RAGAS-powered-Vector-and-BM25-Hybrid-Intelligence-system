PROMPT_TEMPLATES = {
    "default": """Answer using ONLY these facts:
{context}

Question: {question}
- Be concise
- Cite sources as [Page {page}]
- If unsure, state that clearly""",

    "analytical": """Analyze these documents:
{context}

Task: {question}
- Compare/contrast key points
- Identify patterns
- Support claims with evidence"""
}