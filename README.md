# Advanced RAG – AWS Knowledge Assistant

An advanced Retrieval-Augmented Generation (RAG) application that answers AWS-related questions using document retrieval, hybrid search, reranking, and local LLM generation.

## Project Overview

This project demonstrates how to build an end-to-end RAG application that retrieves relevant information from AWS knowledge documents and generates answers using a locally running Large Language Model.

It combines semantic search and keyword search to improve document retrieval and uses a Cross-Encoder to rerank retrieved results before generating answers.

## Architecture

**Document Loading → Text Chunking → Embedding Generation → ChromaDB → Hybrid Retrieval → Reciprocal Rank Fusion → Cross-Encoder Reranking → Relevance Check → Qwen LLM → Answer with Sources**

## Application Screenshot

![AWS Knowledge Assistant](screenshots/advanced-rag-demo.png)

## Key Features

- Document loading and text chunking.
- Semantic embeddings using Sentence Transformers.
- Persistent vector storage using ChromaDB.
- Semantic retrieval using vector similarity search.
- Keyword retrieval using BM25.
- Hybrid retrieval combining vector and keyword search.
- Reciprocal Rank Fusion (RRF) for combining retrieval rankings.
- Cross-Encoder reranking for relevance-based ranking.
- Relevance threshold check before answer generation.
- Local LLM integration using Ollama and Qwen 2.5 3B.
- Streamlit interface for interactive question answering.
- Retrieved source information displayed with generated answers.
- Session-based conversation history.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM | Qwen 2.5 3B |
| LLM Runtime | Ollama |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| Keyword Search | BM25 |
| Hybrid Search | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| Frontend | Streamlit |
| Text Processing | LangChain Text Splitters |
| PDF Processing | PyMuPDF |

## Project Structure

```text
Advanced_RAG_Project/
├── documents/
├── screenshots/
├── chroma_db/
├── app.py
├── rag_pipeline.py
├── ingest.py
├── chunking.py
├── embeddings.py
├── vector_store.py
├── retrieval.py
├── bm25_search.py
├── hybrid_search.py
├── reranking.py
├── generation.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YazhiniV16/Advanced-RAG-AWS-Knowledge-Assistant.git
cd Advanced-RAG-AWS-Knowledge-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Install and start Ollama

Install Ollama and download the model:

```bash
ollama pull qwen2.5:3b
```

Make sure Ollama is running before starting the application.

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

## Example Questions

- What is AWS Glue used for?
- What is Amazon S3?
- What is Amazon Redshift used for?
- What is AWS Lambda?
- How does Amazon Athena query data in S3?

## Future Improvements

- Support additional document formats and larger document collections.
- Improve retrieval evaluation and relevance threshold calibration.
- Add persistent conversation storage.
- Add more advanced retrieval strategies.
- Deploy the application for wider access.

## Author

**Yazhini Vasu**

GitHub: [YazhiniV16](https://github.com/YazhiniV16)


