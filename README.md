# LightRAG — Local GraphRAG Document Intelligence System

A private, local-first GraphRAG implementation using LightRAG for advanced document understanding and information retrieval.

## How it works
Unlike traditional RAG which relies on flat vector similarity, LightRAG builds a comprehensive Knowledge Graph by extracting entities and their relationships. This allows the system to perform complex reasoning, traverse multiple "hops" of information, and provide global insights that standard RAG often misses. It combines graph-based retrieval with vector search to deliver highly contextual and accurate answers.

## Architecture Diagram
```text
.txt files → Ingestion → Entity Extraction (Ollama LLM) → Embedding (nomic-embed-text) → Graph Storage → Query → Final Answer
```

## Query Modes
| Mode | Description |
|------|-------------|
| `naive` | Standard vector-based RAG without graph traversal. |
| `local` | Focuses on neighbors of detected entities for detailed local context. |
| `global` | Aggregates information across the entire knowledge graph for high-level summaries. |
| `hybrid` | Combines local and global graph retrieval for balanced context. |
| `mix` | The most comprehensive mode, integrating graph and vector search results. |

## Project Structure
```text
lightrag-project/
├── data/               # Source documents (.txt)
├── rag_storage/        # Persistent Knowledge Graph and index files
├── src/                # Source code
│   ├── ingest.py       # Single file ingestion script
│   ├── ingest_folder.py # Batch folder ingestion script
│   ├── query.py        # CLI query interface
│   ├── rag_engine.py   # Core LightRAG configuration and engine builder
│   ├── server.py       # FastAPI server implementation
│   └── tokenizer.py    # Custom tokenizer setup
├── main.py             # Entry point
├── pyproject.toml      # Project dependencies and metadata
└── README.md           # Project documentation
```

## Prerequisites
- **Python 3.12+**
- **uv** (Fast Python package manager)
- **Ollama** installed and running
- Required models pulled in Ollama:
  - `llama3.2:3b` (LLM)
  - `nomic-embed-text` (Embedding)

## Setup & Installation

1. **Clone or create the project directory:**
   ```bash
   mkdir lightrag-project
   cd lightrag-project
   ```

2. **Install dependencies with uv:**
   ```bash
   uv sync
   ```

3. **Pull required Ollama models:**
   ```bash
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ```

4. **Ensure Ollama server is running:**
   ```bash
   ollama serve
   ```

## Configuration
Key settings in `src/rag_engine.py` optimized for local execution:
- `llm_model_max_async=1`: Limits concurrency to prevent overloading local GPU/CPU.
- `chunk_token_size=200`: Smaller chunks for more granular entity extraction.
- `entity_extract_max_gleaning=0`: Disables extra passes to speed up ingestion.
- `embedding_dim=768`: Matches the dimension of `nomic-embed-text`.
- `timeout=600`: Extended timeout (10 minutes) for heavy LLM operations.

## Usage

### Single File Ingestion
Ingest a specific text file into the knowledge graph:
```bash
uv run src/ingest.py data/sample.txt
```

### Batch Folder Ingestion
Ingest all `.txt` files from the `data/` directory:
```bash
uv run src/ingest_folder.py
```

### Querying (All 5 Modes)
Query the knowledge graph using different retrieval strategies:
```bash
uv run src/query.py "What are the main themes in the documents?" mix
# Modes: naive, local, global, hybrid, mix
```

### Running FastAPI Server
Start the API server for remote querying:
```bash
uv run uvicorn src/server:app --reload
```
Endpoint: `GET http://localhost:8000/query?q=your+question&mode=mix`

> **Note:** Deleting the `rag_storage/` directory will completely reset the knowledge graph and all indexed data.

## Known Limitations
- **Format Warnings:** `llama3.2:3b` may occasionally output format warnings during entity extraction.
- **Performance:** Ingestion and querying can be slow on CPU-only systems; a GPU is highly recommended.
- **Duplicates:** The system currently does not perform advanced deduplication if the same file is ingested multiple times.

## License
MIT
