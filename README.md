# RAG PDF Pipeline
 
A local Retrieval-Augmented Generation (RAG) pipeline that lets you query your own PDF documents using natural language. Built with SentenceTransformers, ChromaDB, and LLaMA 3.1 via the Groq API.
 
> ⚠️ **Under active development** — expect bugs. See [Known Limitations](#known-limitations) before running.
 
---
 
## How it works
 
```mermaid
flowchart TD
    subgraph Ingestion
        A[PDFs in /data] --> B[Loader\nPyPDF]
        B --> C[Chunker]
        C --> D[Embedder\nSentenceTransformer]
    end
 
    subgraph Query
        E[User Query] --> F[Retrieval Module]
        F --> G[Embed Query\nSentenceTransformer]
    end
 
    D --> H[(VectorStore\nChromaDB)]
    G --> H
    H --> I[Top-K Relevant Chunks]
    I --> J[Prompt Builder]
    J --> K[LLM\nLLaMA 3.1-8b-instant · Groq]
    K --> L[Final Answer]
```
 
The pipeline runs in two stages that converge at the vector store:
 
**Ingestion** — PDFs are loaded with PyPDF, split into chunks, and embedded using SentenceTransformers. Embeddings are stored in a local ChromaDB instance.
 
**Query** — Your natural language query is embedded with the same model, and the top-K most similar chunks are retrieved from ChromaDB. These chunks are injected into a prompt that is sent to LLaMA 3.1-8b-instant via the Groq API, which returns a grounded answer.
 
The `rag.py` module orchestrates both stages end to end.
 
---
 
## Project structure
 
```
.
├── Dockerfile
├── main.py
├── requirements.txt
└── src/
    ├── ingestion/
    │   ├── loader.py        # PyPDF loader (function)
    │   ├── chunker.py       # Text chunker (function)
    │   └── embedding.py     # Embedder class (SentenceTransformers)
    ├── data/                # ← place your PDFs here
    ├── rag/
    │   ├── prompt.py        # Prompt builder + LLM init (Groq / LLaMA 3.1)
    │   └── rag.py           # Pipeline orchestrator
    ├── retrieval/
    │   └── retrieve.py      # Retriever class (calls embedder + vector store)
    └── vectorstore/
        ├── store/           # Auto-created by ChromaDB at runtime
        └── vectorstore.py   # VectorStore class (init DB, add docs)
```
 
---
 
## Quickstart
 
### Prerequisites
 
- [Docker](https://docs.docker.com/get-docker/)
- A [Groq API key](https://console.groq.com/)
### 1. Clone the repo
 
```bash
git clone https://github.com/aka-Kush/RAG-pdf-pipeline.git
cd RAG-pdf-pipeline
```
 
### 2. Add your PDFs
 
Drop any PDF files you want to query into `src/data/`.
 
### 3. Create a `.env` file
 
```bash
echo "GROQ_API_KEY=your_key_here" > .env
```
 
### 4. Build the Docker image
 
```bash
docker build -t rag-pdf-pipeline .
```
 
### 5. Run the container
 
```bash
docker run --env-file .env -it rag-pdf-pipeline
```
 
---
 
## Known Limitations
 
This project is under active development. A few things to be aware of:
 
**No embedding cache / deduplication** — every run re-embeds all PDFs from scratch regardless of whether they've been processed before. Hashing-based deduplication is planned for a future release.
 
**Delete `store/` between runs** — because there's no deduplication yet, re-running without clearing the store will produce duplicate embeddings and degrade retrieval quality. Before each new run:
 
```bash
rm -rf src/vectorstore/store/
```
 
**Bugs are expected** — the pipeline is functional but not hardened. Error handling is minimal in places.
 
---
 
## Configuration
 
| Variable | Description | Required |
|---|---|---|
| `GROQ_API_KEY` | Your Groq API key | Yes |
 
The model is set to `llama-3.1-8b-instant`. To change it, update the model name in `src/rag/prompt.py`.
 
---
 
## Roadmap
 
- [ ] Embedding cache with file hashing (skip already-processed PDFs)
---
 
## License
 
MIT
