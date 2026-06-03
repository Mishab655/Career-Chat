# RAG Chatbot Architecture Overview

This document provides a high-level architecture overview of the Retrieval-Augmented Generation (RAG) chatbot, built to provide career guidance in Data Science and Machine Learning.

## Core Components

### 1. Document Loading
- **Component:** `PyPDFLoader` from LangChain.
- **Responsibility:** Ingests local PDF files from the `data/` directory (e.g., `ds_ml_career_guide.pdf`). It parses the unstructured text content of the documents into LangChain `Document` objects.

### 2. Text Splitting
- **Component:** `RecursiveCharacterTextSplitter`.
- **Responsibility:** Breaks down large documents into smaller, manageable chunks (e.g., 1000 characters) with a slight overlap (e.g., 100 characters). This ensures that related context remains together and fits within the LLM's context window.

### 3. Embeddings & Vector Database (FAISS)
- **Component:** Google Generative AI Embeddings (`models/embedding-001`) and FAISS (Facebook AI Similarity Search).
- **Responsibility:**
  - Converts text chunks into high-dimensional vector embeddings.
  - FAISS stores these embeddings and performs rapid similarity searches.
  - When a user query is received, it returns the **top 7 most relevant chunks** as context.

### 4. LLM Integration
- **Component:** Gemini 1.5 Pro (`langchain-google-genai`).
- **Responsibility:** Generates human-like responses based on the prompt and the retrieved context. It is configured with a low temperature (0.3) to ensure factual and deterministic responses based strictly on the provided documents.

### 5. Chat History & Memory Management
- **Component:** `RunnableWithMessageHistory` and `create_history_aware_retriever`.
- **Responsibility:** Maintains conversation context across interactions.
  - The history-aware retriever reformulates follow-up questions to be standalone, using past conversation context.
  - Chat histories are stored in-memory, keyed by a `session_id`, allowing multi-turn conversations.

### 6. Chat API Endpoint
- **Component:** FastAPI (`main.py`).
- **Responsibility:** Provides the `/chat` RESTful endpoint. It accepts user questions and an optional session ID, interacts with the LangChain RAG pipeline, and returns a JSON response containing both the generated answer and the source document filenames.

## System Workflow

1. **Initialization:** On startup, the system loads all PDFs, chunks them, embeds them, and initializes the FAISS vector store and LangChain retrieval chain.
2. **Query Reception:** The user sends a POST request to `/chat` with their question.
3. **Retrieval:** The history-aware retriever queries FAISS for the top 7 chunks similar to the question (and chat history).
4. **Generation:** The retrieved context and the user's question are sent to the Gemini LLM.
5. **Response:** The LLM generates an answer. The FastAPI endpoint formats this answer along with the source metadata into a JSON response and returns it to the user.
