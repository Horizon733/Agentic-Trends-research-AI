# Research Intelligence Brief

An AI-powered research agent that generates executive intelligence briefs by combining document analysis, web research, and social media trend tracking across Reddit, Twitter/X, and LinkedIn.

The pipeline runs three agents in sequence:

1. **Research Agent** — gathers facts from uploaded documents (via ChromaDB) and the web (via DuckDuckGo)
2. **Trend Agent** — fetches social media trends from Reddit, Twitter/X, and LinkedIn
3. **Synthesis Agent** — merges research and trend findings into a coherent executive brief

## Prerequisites

- **Python 3.10+**
- **Ollama** running locally with a model pulled (default: `qwen3.5:latest`)

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/Horizon733/Agentic-Trends-research-AI.git
cd Agentic-Trends-research-AI/agent
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and start Ollama

Download Ollama from [ollama.com](https://ollama.com/) and pull the default model:

```bash
ollama pull qwen3.5:latest
```

Ensure the Ollama server is running (default: `http://localhost:11434`).

### 5. (Optional) Populate the vector database

Place your PDF or Markdown documents in the `docs/` folder, then run:

```bash
pip install langchain langchain-community unstructured
python populate_db_doc.py
```

This creates embeddings in `chroma_db/` using `sentence-transformers/all-MiniLM-L6-v2`.

## Running the Application

### Streamlit Web UI

```bash
streamlit run app.py
```

Opens a web interface where you can:

- Upload documents (PDF, TXT, MD) via the sidebar
- Enter a research topic in the chat input
- View the synthesized brief with key takeaways, research highlights, trend highlights, and recommended next steps
- Configure the Ollama API base URL and model name in the sidebar

### CLI Mode

```bash
python research-api.py
```

Interactive terminal interface with commands:

| Command | Description |
|---|---|
| `load <folder>` | Load documents from a folder |
| `docs` | Show loaded documents |
| `history` | Show recent pipeline runs |
| `exit` / `quit` | Exit |

Topic prefixes (the full pipeline runs regardless):

- `trends <topic>` — emphasize cross-platform trends
- `reddit <topic>` — emphasize Reddit discussion
- `twitter <topic>` — emphasize Twitter/X discussion
- `linkedin <topic>` — emphasize LinkedIn discussion
- `compare <topic>` — emphasize platform comparison

## Project Structure

```
app.py              # Streamlit web UI
research-api.py     # CLI interface
populate_db_doc.py  # Populate ChromaDB from docs/ folder
requirements.txt    # Python dependencies
docs/               # Place research documents here (PDF, MD)
chroma_db/          # Persisted ChromaDB vector store
```

## Configuration

The Ollama model and API base URL can be changed:

- **Streamlit UI**: Use the sidebar settings panel
- **CLI**: Edit the `ollama_model` config at the top of `research-api.py`

Default configuration:

| Setting | Value |
|---|---|
| API Base URL | `http://localhost:11434/v1` |
| Model | `qwen3.5:latest` |