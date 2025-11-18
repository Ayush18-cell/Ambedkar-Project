"""
rag_pipeline.py

Build a RetrievalQA chain using LangChain + Ollama (Mistral 7B) and Chroma retriever.
"""

from typing import Any
from langchain.chains import RetrievalQA
from langchain.llms import Ollama
from langchain.vectorstores import Chroma

# Ollama model name
OLLAMA_MODEL_NAME = "mistral"  # this assumes `ollama pull mistral` was run

def build_retrieval_qa(vectordb: Chroma) -> RetrievalQA:
    """
    Given a Chroma vector store, build and return a RetrievalQA chain that uses Ollama (Mistral).
    """
    # Create retriever
    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    # Initialize Ollama LLM wrapper (locally)
    # You can pass model_kwargs if you like (temperature, max_tokens, etc.)
    # Note: different langchain/ollama wrappers accept different init args.
    # Keep only commonly supported args to avoid pydantic validation errors.
    llm = Ollama(model=OLLAMA_MODEL_NAME, temperature=0.0)

    # Build RetrievalQA chain (default chain_type='stuff' is fine for small context)
    qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True)
    return qa
