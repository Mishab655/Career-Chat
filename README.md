# RAG Chatbot: Data Science & ML Career Guidance

This project is a FastAPI-based Retrieval-Augmented Generation (RAG) chatbot designed to provide career guidance for aspiring Data Scientists and Machine Learning Engineers. It uses FAISS for vector storage, LangChain for RAG orchestration, and the Gemini API for response generation.

## Features
- **Retrieval-Augmented Generation (RAG):** Accurately answers questions based on a provided knowledge base (PDF documents).
- **Vector Database:** Uses FAISS for efficient similarity search (configured to return the top 7 context documents).
- **LLM Integration:** Powered by Google's Gemini 1.5 Pro via LangChain.
- **Memory Management:** Retains conversation context across multiple turns using `session_id`.
- **Source Tracking:** Returns the filenames of the source documents used to generate the answer.
- **API Framework:** Built with FastAPI, providing high performance and auto-generated Swagger UI documentation.

## Setup Instructions

### 1. Prerequisites
- Python 3.9+
- A Gemini API Key from Google AI Studio.

### 2. Installation
Clone the repository (or extract the zip file) and install the dependencies:

```bash
pip install -r requirements.txt
```

### 3. Environment Variables
Copy the `.env.example` file to `.env` and add your API key:
```bash
cp .env.example .env
```
Edit `.env` and set:
`GEMINI_API_KEY=your_gemini_api_key_here`

### 4. Data Preparation
To generate the sample "Data Science and Machine Learning Career Guide" PDF:
```bash
mkdir data
python generate_pdf.py
```
*(Alternatively, place any PDF files you want the chatbot to read inside the `data/` directory).*

### 5. Running the Application
Start the FastAPI server using Uvicorn:
```bash
uvicorn main:app --reload
```
The server will start at `http://localhost:8000`.

## API Documentation

FastAPI automatically generates interactive documentation. You can access it by navigating to:
- **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)

### `/chat` Endpoint
- **URL:** `/chat`
- **Method:** `POST`
- **Request Body (JSON):**
  ```json
  {
    "question": "What programming languages are required for Data Science?",
    "session_id": "user_123"
  }
  ```
  *(Note: `session_id` is optional. If omitted, a default session is used).*

- **Response (JSON):**
  ```json
  {
    "answer": "According to the context, Python is the most popular language due to its extensive ecosystem of libraries like Pandas, NumPy, Scikit-Learn, TensorFlow, and PyTorch. R is also used for statistical analysis, while SQL is essential for data querying.",
    "sources": [
      "data\\ds_ml_career_guide.pdf"
    ]
  }
  ```

## Architecture Overview
For a detailed explanation of the system components, see [architecture_overview.md](architecture_overview.md).
