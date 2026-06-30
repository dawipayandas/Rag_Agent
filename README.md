# RAG Agent Demo

This project indexes a blog post into Chroma, then uses a LangChain agent to answer questions with retrieval-backed context.

## Setup

1. Create a virtual environment and install dependencies.
2. Copy `.env.example` to `.env` and add your Google API key.
3. Run the app with `python main.py` or `python -m rag_agent`.

## Local Files

The generated Chroma database lives in `chroma_langchain_db/` and is ignored by Git.

## Environment

Keep secrets in `.env` only. Do not commit that file.

To enable LangSmith tracing, set `LANGSMITH_TRACING=true` and provide `LANGSMITH_API_KEY`. You can also set `LANGSMITH_PROJECT` to group runs under a project name.
