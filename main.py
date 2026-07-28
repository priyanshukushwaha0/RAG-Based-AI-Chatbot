import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from rag_graph import query_rag_pipeline

app = FastAPI(
    title="Agentic AI RAG Chatbot API",
    description="Groq + LangGraph RAG Backend Engine",
    version="1.0.0"
)

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    final_answer: str
    retrieved_context_chunks: List[str]
    confidence_score: float
    is_grounded: bool

@app.get("/")
def health_check():
    return {"status": "online", "message": "Groq RAG Chatbot API is active."}

@app.post("/chat", response_model=QueryResponse)
def chat_endpoint(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question string cannot be empty.")
    
    try:
        pipeline_output = query_rag_pipeline(request.question)
        return QueryResponse(
            final_answer=pipeline_output["final_answer"],
            retrieved_context_chunks=pipeline_output["retrieved_chunks"],
            confidence_score=pipeline_output["confidence_score"],
            is_grounded=pipeline_output["is_grounded"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)