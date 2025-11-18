"""
qa.py

Helper to ask a question using the RetrievalQA chain and format a friendly answer.
"""

from typing import Any, Dict, Tuple
from langchain.chains import RetrievalQA

def ask_question(qa_chain: RetrievalQA, question: str) -> str:
    """
    Ask a question to the provided RetrievalQA chain.
    Returns the answer text (string). Also handles simple errors.
    """
    try:
        result = qa_chain({"query": question})
        # result commonly contains 'result' (answer text) and 'source_documents'
        answer = result.get("result") or result.get("answer") or str(result)
        # Optionally include snippet of sources or not. For CLI keep it concise.
        return answer.strip()
    except Exception as e:
        return f"[Error while querying LLM] {e}"
