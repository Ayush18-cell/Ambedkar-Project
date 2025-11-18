"""
loader.py

Load the provided speech text into a LangChain Document (list of one Document)
"""

from pathlib import Path
from typing import List

from langchain.document_loaders import TextLoader
from langchain.schema import Document

def load_speech(path: Path) -> List[Document]:
    """
    Load the speech.txt and return a list of LangChain Document(s).
    Keeps the original newline formatting.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Place speech.txt in the data/ directory.")

    loader = TextLoader(str(path), encoding="utf-8")
    docs = loader.load()
    # TextLoader returns a list of Document
    return docs
