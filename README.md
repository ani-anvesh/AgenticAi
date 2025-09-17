# AgenticAi — Multi‑Agent Notebook Suite

**License:** Apache 2.0  
**Repo root:** `AgenticAi/`

This repository is a collection of self‑contained, example‑driven agents and utilities (mostly as Jupyter notebooks), plus a small shared runtime for tool‑calling via [LiteLLM](https://github.com/BerriAI/litellm). It’s set up so you can open a notebook, run a few cells, and get a working demo agent (meeting assistant, SQL agent, YouTube Q&A, captioning, etc.).

---

## 📦 What’s Inside (Project Overview)

Each item below is a “mini‑project” housed as a notebook under `notebooks/`. They share helpers in `scripts/` and `utils/`.

- **AI_Meeting_Assistant** — Local audio capture → Whisper transcription → timestamps/time‑zones; scaffolding for meeting notes and summaries.
- **data_visualization_agent** — LLM‑assisted data exploration and plotting with LangChain; supports local (Ollama) and IBM watsonx.ai backends.
- **food_calorie_estimator** — Prototype that sends an image to a caption/vision endpoint and infers calories/ingredients (baseline stub).
- **game_frameword_agent** — (typo: _framework_) A tool‑calling playground powered by `scripts/game_framework.py` + LiteLLM’s function‑calling interface.
- **ice_breaker_bot** — LlamaIndex‑based retrieval + simple Gradio UI for ice‑breaker suggestions.
- **image_captioning** — Minimal image → caption pipeline using a hosted or local vision model endpoint.
- **quasi_agent** — Another tool‑calling demo wired to a **custom local Gemma** endpoint via LiteLLM custom provider.
- **simser_chroma** — Quick semantic search demo using ChromaDB and local embeddings (e.g., via Ollama/HF).
- **sql_agent** — LangChain SQL agent toolkit against a local SQLite DB (or your RDBMS) with natural‑language queries.
- **story_teller** — Text‑to‑speech storytelling (gTTS/Audio playback) with optional Torch voice pipelines.
- **summarize_rag** — Simple RAG pipeline with FAISS vectors + LangChain (load → split → embed → query).
- **youtube_qa_agent** — Fetch YouTube transcripts and Q&A over content using LangChain (Ollama + IBM options).

**Shared runtime & config**

- `scripts/game_framework.py` — Lightweight agent loop around LiteLLM `completion(...)` with tool‑calling support.
- `scripts/tool_decorator.py` — Decorator + registry to author functions as “tools” (OpenAI function tool schema builder).
- `utils/customlitellm.py` — Registers a custom LiteLLM provider (`MyGemmaLLM`) that forwards chat calls to **http://localhost:8000/chat**.
- `config.yaml` — Example LiteLLM `custom_provider_map` pointing `"custom_gemma_local"` → `my_custom_llm` handler.
- `data/` — Toy artifacts used by some notebooks (e.g., `companyPolicies.txt`, `foodIngrediant.json`, `profile.pdf`).

---

## 🗂️ Repository Layout (Detailed Breakdown)

```
AgenticAi/
├── LICENSE                       # Apache-2.0
├── README.md                     # (placeholder in zip) — this file replaces it
├── config.yaml                   # LiteLLM custom provider mapping
├── data/
│   ├── companyPolicies.txt
│   ├── foodIngrediant.json
│   └── profile.pdf
├── notebooks/                    # Each notebook = a self-contained mini-project
│   ├── AI_Meeting_Assistant.ipynb
│   ├── data_visualization_agent.ipynb
│   ├── food_calorie_estimator.ipynb
│   ├── game_frameword_agent.ipynb
│   ├── ice_breaker_bot.ipynb
│   ├── image_captioning.ipynb
│   ├── quasi_agent.ipynb
│   ├── simser_chroma.ipynb
│   ├── sql_agent.ipynb
│   ├── story_teller.ipynb
│   ├── summarize_rag.ipynb
│   └── youtube_qa_agent.ipynb
├── outputs/                      # (placeholder)
├── scripts/
│   ├── game_framework.py
│   └── tool_decorator.py
└── utils/
    └── customlitellm.py
```

### Notable Python modules

- **LiteLLM** (`litellm`) — Used to unify chat/completions across providers and enable function/tool calling.
- **LangChain** (`langchain`, `langchain_community`, `langchain_experimental`, `langchain_ollama`, `langchain_ibm`) — Chains, agents, vector stores, and provider adaptors.
- **LlamaIndex** (`llama-index`) — Used by _ice_breaker_bot_.
- **Vector DBs & embeddings** — `chromadb`, `faiss-cpu`, `sentence-transformers`, `transformers`.
- **Audio & speech** — `whisper` (OpenAI whisper), `sounddevice` (PortAudio), `scipy`, `gTTS`.
- **UI** — `gradio`, `matplotlib`, `IPython.display`.
- **Utilities** — `requests`, `numpy`, `pandas`, `Pillow`, `wget`, `youtube-transcript-api`.

> **Tip:** Some packages (Whisper/FAISS/PortAudio/Torch) are platform‑specific. See setup notes below.

---

## 🚀 Quick Start (Environment & Common Setup)

> **Python:** 3.10+ recommended

```bash
# 1) Create and activate a virtual env
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Upgrade pip
pip install -U pip

# 3) Core deps (common to most notebooks)
pip install jupyterlab litellm langchain langchain-community langchain-core             chromadb faiss-cpu sentence-transformers transformers             gradio requests numpy pandas pillow ipython youtube-transcript-api wget

# 4) Audio / speech (used by several notebooks)
pip install openai-whisper sounddevice scipy gTTS

# 5) (Optional) Provider-specific
pip install langchain-ollama langchain-ibm ibm-watsonx-ai llama-index

# 6) (Optional) GPU acceleration
# Install a Torch build matching your CUDA if you have an NVIDIA GPU.
# See: https://pytorch.org/get-started/locally/
```

**System packages you may need**

- **FFmpeg** (for Whisper & audio): `brew install ffmpeg` (macOS), `sudo apt-get install ffmpeg` (Ubuntu).
- **PortAudio** (for `sounddevice`): `brew install portaudio` (macOS), `sudo apt-get install portaudio19-dev` (Ubuntu).
- **FAISS**: if `faiss-cpu` fails on Apple Silicon/Windows, see the FAISS install docs for alternatives.

**Local backends** (optional)

- **Ollama** (for local LLMs/embeddings): install from <https://ollama.com>, then `ollama serve` and `ollama pull llama3`.
- **Custom Gemma server** (for `quasi_agent` / `game_frameword_agent`): run a FastAPI (or similar) chat server at `http://localhost:8000/chat` returning an OpenAI‑style response. See `utils/customlitellm.py` for the expected schema.

---

## ▶️ How to Run Each Mini‑Project (Usage)

Open JupyterLab: `jupyter lab`, then open any notebook in `notebooks/` and run cells top‑to‑bottom.

Below are the **extra steps** per project when applicable:

### 1) AI_Meeting_Assistant

- **Deps:** `openai-whisper`, `sounddevice`, `scipy`, `numpy`, `ffmpeg` installed system‑wide.
- **Run:** Start the notebook, allow microphone access, record → transcribe → summarize.
- **Notes:** Set your default input device if `sounddevice` cannot auto‑select (see the error message for device indices).

### 2) data_visualization_agent

- **Deps:** `langchain`, `matplotlib`, optional `langchain-ollama`, `langchain-ibm`, `ibm-watsonx-ai`.
- **Run:** Provide a CSV/DataFrame, then use the agent to suggest plots and generate code.
- **Optional:** For IBM watsonx.ai, export `WATSONX_APIKEY`/project credentials; for Ollama ensure `ollama serve` is running.

### 3) food_calorie_estimator

- **Deps:** `Pillow`, `requests`.
- **Run:** Upload an image; the notebook demonstrates sending base64 image content to a caption/vision endpoint and inferring calories.
- **Note:** Replace the placeholder endpoint with your own (e.g., BLIP/Florence/InternVL/OWL‑ViT server).

### 4) game_frameword_agent (tool‑calling framework)

- **Deps:** `litellm`.
- **Run:** Explore `scripts/game_framework.py` and `scripts/tool_decorator.py`; register a few Python functions with `@register_tool(...)`, then let the LLM choose tools to call.
- **Custom LLM:** Update `config.yaml` / `utils/customlitellm.py` to point to your local model server or a hosted model.

### 5) ice_breaker_bot

- **Deps:** `llama-index`, optional `gradio`.
- **Run:** Ingest target profile text (e.g., from `data/profile.pdf`), build an index, and generate ice‑breakers; add Gradio for a quick UI.

### 6) image_captioning

- **Deps:** `Pillow`, `requests`.
- **Run:** Provide an image and call your caption model endpoint; swap in a local model if desired.

### 7) quasi_agent

- **Deps:** `litellm`; uses the **custom Gemma** provider.
- **Run:** Ensure a server exists at `http://localhost:8000/chat` that accepts {"messages": [...]} and returns `choices` in OpenAI format; then run the notebook.

### 8) simser_chroma

- **Deps:** `chromadb`, embeddings (`sentence-transformers` or Ollama/HF via LangChain).
- **Run:** Create a Chroma collection, add texts, query for similar items. Persist to disk if needed.

### 9) sql_agent

- **Deps:** `langchain`, `langchain-community`, `faiss-cpu` (for doc vectors if used), your DB driver (`sqlite3` is built‑in).
- **Run:** Point the agent to a SQLite file or connection string and use natural language to query. Prefer **read‑only** connections in demos.

### 10) story_teller

- **Deps:** `gTTS`, `IPython.display`, optional `torch` if you experiment with neural TTS.
- **Run:** Generate a short story with an LLM, synthesize to audio, and play in‑notebook.

### 11) summarize_rag

- **Deps:** `langchain`, `faiss-cpu`, `transformers`, `sentence-transformers`, `wget`.
- **Run:** Download sample docs, chunk, embed, store in FAISS, and ask questions over the corpus.

### 12) youtube_qa_agent

- **Deps:** `youtube-transcript-api`, `langchain`, optional `langchain-ollama` or IBM watsonx.ai libs.
- **Run:** Provide a YouTube URL, fetch transcripts (if available), and query. Cache transcripts for repeatability.

---

## 🔧 Configuration (LiteLLM custom provider)

- `config.yaml` showcases a `custom_provider_map` that points to a handler name used by LiteLLM.
- `utils/customlitellm.py` defines `MyGemmaLLM(CustomLLM)` which forwards requests to `http://localhost:8000/chat`.
- Ensure you **register** the custom provider with LiteLLM before calling it (see the LiteLLM docs for `register_provider`).

Example (pseudocode):

```python
import litellm
from utils.customlitellm import MyGemmaLLM

# Register once in your process
litellm.register_llm_provider("custom_gemma_local", MyGemmaLLM())

# Then call
from litellm import completion
resp = completion(model="custom_gemma_local/gemma", messages=[{"role":"user","content":"hi"}])
```

---

## ✅ Testing & Reproducibility

- Prefer deterministic seeds where models allow it.
- For notebooks, consider adding **`papermill`** or **`nbmake`/`nbval`** to run smoke tests in CI.
- Add `tests/` for any pure‑Python helpers (e.g., tool schemas), and wire a GitHub Action that executes select notebooks headlessly.

---

## 🛠️ Future Optimizations (Per Project)

- **AI_Meeting_Assistant**

  - Add **VAD** (voice activity detection) and **diarization** (e.g., Pyannote) for multi‑speaker meetings.
  - Stream transcription and incremental summarization; export to Markdown/Notion.

- **data_visualization_agent**

  - Auto‑guardrail code (sanitize `matplotlib`/`pandas` operations), and provide an **explain plan** before execution.
  - Add chart critique (e.g., “too many categories”, “use log scale”), and a gallery export.

- **food_calorie_estimator**

  - Move to a true **nutrition model**: detect items (object detection), portion estimation (scale cues), then look up **USDA SR** or nutritionix.
  - Keep an audit trail (image → detections → calories) for transparency.

- **game_frameword_agent**

  - Factor into a small **package** with typed tool schemas (Pydantic), retries, and structured logging.
  - Support **multi‑tool** calls, parallelization, and state serialization (for pause/resume).

- **ice_breaker_bot**

  - Add web scrapers (LinkedIn/website) with **rate‑limit aware** fetching; store in a persistent vector DB.
  - PII scrubbing + safety filters; zero‑shot style controls (warm, witty, formal).

- **image_captioning**

  - Switch to local captioners (BLIP‑2, InstructBLIP, Florence‑2) to reduce latency/cost; add **caption‑→‑tags** conversion.

- **quasi_agent**

  - Merge with `game_framework` APIs; add **tool‑result memory** and reflection loops; test with synthetic tool suites.

- **simser_chroma**

  - Persist collections; experiment with **bge‑small‑en** vs **nomic‑embed‑text** vs **mxbai‑embed‑large**.
  - Add hybrid search (keyword + vector) and **Rerankers** (e.g., Cohere/RRF).

- **sql_agent**

  - Enforce **read‑only** by default; add SQL **EXPLAIN** + sandbox. Generate schema‑aware prompts and caching of results.
  - Provide a sample SQLite DB and fixtures for reproducible demos.

- **story_teller**

  - Explore neural TTS (Coqui‑TTS, StyleTTS2) with **emotion/style** controls; stream audio to the browser.

- **summarize_rag**

  - Better chunking (overlap/semantic/markdown) and evaluation (answer faithfulness, context coverage).
  - Add persistence (FAISS on disk) and a small API server for queries.

- **youtube_qa_agent**
  - Cache transcripts, detect multi‑language, and back‑fill with ASR if transcripts disabled.
  - Add **map‑reduce** summarization and chapterization; export highlights.

**Cross‑cutting**

- Create a **`pyproject.toml`** and a **consolidated `requirements.txt`** with optional extras (e.g., `.[audio]`, `.[ibm]`).
- Add `.env`/`pydantic-settings` for secrets; instrument with `structlog` and `rich` tracebacks.
- Provide a small **CLI** entry point for each notebook (invoke the core logic without Jupyter).
- Pre‑commit hooks: `black`, `ruff`, `mypy`, `nbstripout`.

---

## 📚 Reference Requirements (suggested baseline)

> Keep this in the repo as `requirements.txt` and adjust by platform.

```txt
# Core
jupyterlab
litellm
langchain
langchain-community
langchain-core
chromadb
faiss-cpu
sentence-transformers
transformers
gradio
requests
numpy
pandas
pillow
ipython
youtube-transcript-api
wget

# Audio / Speech
openai-whisper
sounddevice
scipy
gTTS

# Providers (optional)
langchain-ollama
langchain-ibm
ibm-watsonx-ai
llama-index
```

---

## 📄 License

This project is licensed under the **Apache License 2.0**. See `LICENSE` for details.
