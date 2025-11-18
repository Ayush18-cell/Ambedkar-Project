"""
Entry point for AmbedkarGPT-Intern-Task.

Usage:
    python src/main.py

This script will:
- Load speech.txt
- Split into chunks
- Create/load Chroma DB with embeddings (persisted in ./chroma_db)
- Create a RetrievalQA chain using Ollama (mistral)
- Run an interactive CLI loop to answer user questions
"""

import os
from pathlib import Path

from loader import load_speech
from splitter import split_documents
from embed_store import create_or_load_vectorstore
from rag_pipeline import build_retrieval_qa
from qa import ask_question

# paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SPEECH_PATH = DATA_DIR / "speech.txt"
PERSIST_DIR = BASE_DIR / "chroma_db"

def prepare_pipeline(recreate_index: bool = False):
    # 1. Load text
    docs = load_speech(SPEECH_PATH)

    # 2. Split into chunks
    chunks = split_documents(docs, chunk_size=500, chunk_overlap=100)

    # 3. Create or load vectorstore (persisted)
    vectordb = create_or_load_vectorstore(chunks, persist_directory=str(PERSIST_DIR), recreate=recreate_index)

    # 4. Create retrieval QA chain
    qa_chain = build_retrieval_qa(vectordb)

    return qa_chain

def main():
    print("AmbedkarGPT - Q&A (local prototype)\n")
    if not SPEECH_PATH.exists():
        print(f"ERROR: speech.txt not found at {SPEECH_PATH}")
        return

    # If the user wants to force index rebuild, they can set env var REBUILD_INDEX=1
    recreate = os.environ.get("REBUILD_INDEX", "0") == "1"
    if recreate:
        print("REBUILD_INDEX=1 detected: Rebuilding embeddings/index...")

    qa_chain = prepare_pipeline(recreate_index=recreate)

    print("\nReady. Type a question (or 'exit'/'quit' to stop).")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting. Goodbye.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        # ask the question and print the answer
        answer = ask_question(qa_chain, question)
        print("\nAmbedkarGPT:", answer)

if __name__ == "__main__":
    main()
