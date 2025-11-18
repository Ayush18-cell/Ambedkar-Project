"""
embed_store.py

Create embeddings using HuggingFaceEmbeddings (all-MiniLM-L6-v2) and store them in Chroma.
Supports persisting the vectorstore to disk so you don't recreate embeddings every run.
"""

import os
from typing import List
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.schema import Document

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def create_or_load_vectorstore(documents: List[Document], persist_directory: str = "./chroma_db", recreate: bool = False) -> Chroma:
    """
    Create a Chroma vector store from the provided documents, or load it if already present.

    Parameters:
      - documents: list of langchain.schema.Document to embed
      - persist_directory: folder path where chroma will persist data
      - recreate: if True, delete the persist_directory and recreate embeddings

    Returns:
      - Chroma vector store instance (in-memory client but persisted to disk)
    """
    # ensure persist directory exists
    os.makedirs(persist_directory, exist_ok=True)

    # If user wants to recreate, remove the directory contents
    if recreate:
        try:
            for fname in os.listdir(persist_directory):
                path = os.path.join(persist_directory, fname)
                if os.path.isfile(path):
                    os.remove(path)
                else:
                    # ignore subfolders or attempt to remove
                    pass
        except Exception:
            # best-effort; we continue to recreate below
            pass

    # Instantiate embeddings (HuggingFace local model)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    # Some versions of Chroma/chromadb expect an embedding provider object that
    # exposes `embed_documents`, `embed_query` and a callable `name()` method.
    # Create a thin wrapper around the LangChain HuggingFaceEmbeddings to
    # provide that interface.
    class _ChromaEmbeddingWrapper:
        """Wrapper that exposes attributes expected by LangChain/Chroma.

        embed_documents and embed_query are objects that are callable and also
        expose a .name() method (callable). This avoids issues where bound
        methods lose attached attributes.
        """
        def __init__(self, emb):
            self._emb = emb

            # create callable objects with a .name() method
            class _CallableWithName:
                def __init__(self, fn, name_fn):
                    self._fn = fn
                    self._name_fn = name_fn
                # chromadb expects signature: (self, input)
                def __call__(self, input):
                    return self._fn(input)
                def name(self):
                    return self._name_fn()

            def _docs_fn(texts):
                if hasattr(self._emb, 'embed_documents'):
                    return self._emb.embed_documents(texts)
                if hasattr(self._emb, 'embed_query'):
                    return [self._emb.embed_query(t) for t in texts]
                raise RuntimeError('Underlying embedding object has no embed_documents/embed_query')

            def _query_fn(text):
                if hasattr(self._emb, 'embed_query'):
                    return self._emb.embed_query(text)
                r = _docs_fn([text])
                return r[0] if r else []

            name_fn = lambda: getattr(self._emb, 'model_name', 'hf-embeddings')

            self.embed_documents = _CallableWithName(_docs_fn, name_fn)
            self.embed_query = _CallableWithName(_query_fn, name_fn)

        def name(self):
            return getattr(self._emb, 'model_name', 'hf-embeddings')

    embedding_fn = _ChromaEmbeddingWrapper(embeddings)

    # If directory already has persisted chroma, load it; otherwise create and persist
    try:
        vectordb = Chroma(persist_directory=persist_directory, embedding_function=embedding_fn)
        # If vectordb has no embeddings yet, safely add documents
        if vectordb._collection.count() == 0:  # note: uses internal API to check emptiness
            vectordb.add_documents(documents)
            vectordb.persist()
    except Exception:
        # fallback: create from documents using the compatible wrapper
        vectordb = Chroma.from_documents(documents=documents, embedding=embedding_fn, persist_directory=persist_directory)
        vectordb.persist()

    return vectordb
