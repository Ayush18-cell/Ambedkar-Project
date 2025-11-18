"""
splitter.py

Take loaded Documents and split into chunks for embedding.
"""

from typing import List
from langchain.schema import Document
try:
    # newer versions: plural package
    from langchain.text_splitters import CharacterTextSplitter
except Exception:
    # fallback for some langchain versions
    from langchain.text_splitter import CharacterTextSplitter

def split_documents(documents: List[Document], chunk_size: int = 500, chunk_overlap: int = 100) -> List[Document]:
    """
    Split documents into smaller overlapping chunks.
    Returns a list of Document objects (same type as input) ready for embeddings.
    """
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        keep_separator=True
    )

    all_chunks = []
    for doc in documents:
        text = doc.page_content
        chunks = splitter.split_text(text)
        # map to Document objects preserving metadata if any
        for i, chunk in enumerate(chunks):
            metadata = doc.metadata.copy() if doc.metadata else {}
            metadata.update({"chunk": i})
            all_chunks.append(Document(page_content=chunk, metadata=metadata))
    return all_chunks
