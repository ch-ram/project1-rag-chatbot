# Project 1: Document Q&A RAG Chatbot

A Docker-based Retrieval-Augmented Generation chatbot using
FastAPI, LangChain, Ollama, FAISS, BM25 and FlashRank.

## Architecture

User / Frontend
    |
FastAPI (Docker)
    |
Hybrid Retrieval (FAISS + BM25)
    |
FlashRank Reranking
    |
LangChain RAG Pipeline
    |
Ollama (Host Machine)

Redis runs as a separate Docker service.
Documents and FAISS indexes are stored in persistent local data directories.

## Features

- Multi-format document ingestion and OCR support
- Hybrid semantic and keyword retrieval
- FlashRank reranking
- Document-grounded question answering
- Original uploaded filename preservation
- Server-Sent Events streaming
- Conversation memory
- Persistent FAISS storage
- Structured logging
- Automated unit and regression tests

## Prerequisites

- Git
- Docker Desktop with Docker Compose
- Ollama installed on the host machine
- Sufficient RAM and disk space for the Docker image and local models

Python 3.12 is used inside the application container.

## Local Models

Run these commands on Windows or macOS:

    ollama pull llama3.2:3b
    ollama pull nomic-embed-text
    ollama list

Ensure Ollama is running before starting the application.

## Windows Setup (PowerShell)

From the project root:

    if (-not (Test-Path .env)) { Copy-Item .env.example .env }

    docker compose --env-file .env -p rag-dev -f docker/docker-compose.yml up -d --build app redis

## macOS Setup (Terminal)

From the project root:

    test -f .env || cp .env.example .env

    docker compose --env-file .env -p rag-dev -f docker/docker-compose.yml up -d --build app redis

The first build may take considerable time because of the ML dependencies.

## API Access

- Health: http://localhost:8000/health
- Swagger UI: http://localhost:8000/docs

Check the application's health:

    curl http://localhost:8000/health

On Windows PowerShell, use curl.exe if required.

## API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | /health | Application health |
| POST | /api/v1/query | Question answering |
| POST | /api/v1/query/stream | Streaming responses |
| POST | /api/v1/upload | Document upload |
| POST | /api/v1/ingest | Document ingestion |
| DELETE | /api/v1/sessions/{session_id} | Clear conversation |

Use Swagger UI to upload a document and submit a question.
A fresh installation requires documents to be ingested before
document-based retrieval can be validated.

## Development Workflow

1. Clone the repository and switch to the assigned branch.
2. Create a local .env from .env.example.
3. Download the required Ollama models.
4. Build and start the Docker services.
5. Verify API health and upload a test document.
6. Run automated tests.
7. Commit changes on a feature branch.
8. Open a pull request targeting develop.
9. Complete CI validation and code review before merging.

## Data and Secret Management

Do not commit:

- Local .env files
- API keys or credentials
- Python virtual environments
- Generated FAISS indexes
- Model caches
- Local backups

Each contributor maintains their own local document index.

## Project Structure

    src/                 Application source code
    src/api/             FastAPI endpoints
    src/frontend/        Streamlit frontend source
    src/ingestion/       Document processing and embeddings
    src/retrieval/       Hybrid retrieval and reranking
    src/generation/      RAG generation and memory
    src/utils/           Configuration and logging
    tests/               Automated tests
    docker/              Docker deployment configuration
    monitoring/          Monitoring configuration
    .github/workflows/   CI/CD workflows

## Validation Status

- Clean Linux amd64 Docker image build: Passed
- Unit and regression tests: 18 passed
- Document upload and question answering: Passed
- Streaming API: Passed
- Container recreation and index persistence: Passed
- Original filename preservation: Passed
- Native macOS and Apple Silicon validation: Pending
- Frontend deployment validation: Pending

## Known Improvements

- Replace the deprecated fitz import.
- Optimize Docker image size.
- Improve model cache persistence.
- Complete platform-specific dependency locking.
