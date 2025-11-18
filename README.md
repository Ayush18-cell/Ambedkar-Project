# AmbedkarGPT - Local RAG Q&A Prototype

A small Retrieval-Augmented Generation (RAG) prototype that:
- loads `data/speech.txt`
- splits it into chunks
- creates/loads a Chroma vector store with HuggingFace embeddings
- builds a RetrievalQA chain and queries a local Ollama LLM (mistral)

This README shows how to set up the Python environment, install dependencies, install and run Ollama (local LLM), and run the project.

---

## Prerequisites
- Python 3.11+ installed and available as `python` on PATH
- Git (optional)
- Recommended: at least 8 GB RAM if you plan to run the Mistral 7B model locally with Ollama

Note: If your machine has less RAM, consider using a cloud VM with more memory, using a smaller local model, or using an external LLM provider (OpenAI).

## Quick setup (Windows PowerShell)

1. Create and activate a virtual environment (from project root):

```powershell
python -m venv .\venv
. .\venv\Scripts\Activate.ps1
```

If PowerShell rejects script execution, either run the one-time bypass:
```powershell
powershell -ExecutionPolicy Bypass -NoProfile -Command ". .\venv\Scripts\Activate.ps1"
```
or set a safe user policy:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

2. Install Python dependencies

Use the cleaned requirements file included in the repo:

```powershell
pip install -r requirements_clean.txt
```

If you prefer a single canonical file, rename `requirements_clean.txt` to `requirements.txt`.

## Install and run Ollama (local LLM)

The project uses Ollama's `mistral` model by default. Ollama is a separate runtime (not a pip package). Follow one of these options:

### WSL2 (recommended on Windows)
1. Install WSL and Ubuntu (if not already):
```powershell
wsl --install -d ubuntu
```
2. Open the Ubuntu terminal and install Ollama (see https://ollama.com/docs for latest instructions). Typical installer:
```bash
curl -sSf https://ollama.com/install.sh | sh
```
3. Pull the `mistral` model (this downloads model weights):
```bash
ollama pull mistral
```
4. Test Ollama (basic run):
```bash
ollama run mistral --prompt "Hello from Ollama"
```

### Docker / Linux / macOS
Follow Ollama's official docs: https://ollama.com/docs

Important: Mistral 7B requires several GB of RAM. The run error you may see is: "model requires more system memory (4.5 GiB) than is available". Use a machine with >=8GB RAM for comfortable operation.

## Run the project

Activate the venv (PowerShell):
```powershell
. .\venv\Scripts\Activate.ps1
```

Run interactively:
```powershell
python src\main.py
```

Run with a single piped question (non-interactive):
```powershell
echo 'Give a one-sentence summary' | python src\main.py
```

Environment variables:
- `REBUILD_INDEX=1` — force rebuilding embeddings/index (set before running)

## Notes about embeddings and models
- The repo uses `sentence-transformers/all-MiniLM-L6-v2` for embeddings — these are downloaded to your HF cache on first run.
- If you see HF symlink warnings on Windows, it's informative only; you can disable them by setting `HF_HUB_DISABLE_SYMLINKS_WARNING=1`.

## If Ollama isn't an option
1. Use an external provider (OpenAI) — set `OPENAI_API_KEY` and modify `src/rag_pipeline.py` to use the OpenAI LLM instead of Ollama (or ask me to add a fallback). This is the fastest way to get generation working.
2. Use a smaller local model with `transformers` and LangChain local wrappers. Lower quality but runs on low-RAM machines.

## Troubleshooting
- `ModuleNotFoundError: No module named 'langchain.document_loaders'` — ensure you installed the project dependencies into the activated venv.
- `Could not find a version that satisfies the requirement requirements.txt` — use `pip install -r requirements.txt` (or `requirements_clean.txt`) — do not run `pip install requirements.txt`.
- `model requires more system memory` — install/run Ollama on a machine with more RAM or use a smaller model/provider.

## Development notes
- Entry point: `src/main.py`
- Important modules:
  - `src/loader.py` — loads `data/speech.txt`
  - `src/splitter.py` — splits text into chunks for embeddings
  - `src/embed_store.py` — builds/loads Chroma vector store
  - `src/rag_pipeline.py` — wires the retriever + LLM (Ollama by default)
  - `src/qa.py` — small helper to query the chain

## Want me to help further?
- I can add an OpenAI fallback or a small local-transformers fallback to make the app work without Ollama.
- I can also add a short automated test that runs a sample query and verifies the pipeline.

---

© Project
