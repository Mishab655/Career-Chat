from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_core import rag_bot
import uvicorn
import os

app = FastAPI(
    title="Data Science Career Guidance RAG API",
    description="A Retrieval-Augmented Generation (RAG) chatbot using FAISS, LangChain, and Gemini API.",
    version="1.0.0"
)

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Chat endpoint for the RAG chatbot.
    Accepts a question and returns the generated answer.
    """
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured.")
        
    try:
        response = rag_bot.ask(request.question)
        return ChatResponse(
            answer=response["answer"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
