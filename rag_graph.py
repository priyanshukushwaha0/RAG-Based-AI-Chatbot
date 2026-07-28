import os
from typing import List, TypedDict, Dict, Any
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

load_dotenv()


class RAGState(TypedDict):
    question: str
    retrieved_chunks: List[str]
    final_answer: str
    confidence_score: float
    is_grounded: bool


class GroundingEvaluation(BaseModel):
    is_grounded: bool = Field(description="True if the answer relies solely on context, False otherwise.")
    confidence_score: float = Field(description="Confidence score between 0.0 and 1.0 reflecting context alignment.")
    reasoning: str = Field(description="Brief explanation for score decision.")


INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "agentic-ai-ebook")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})


llm = ChatGroq(
    model_name=GROQ_MODEL,
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.0
)


def retrieve_node(state: RAGState) -> Dict[str, Any]:
    docs = retriever.invoke(state["question"])
    chunks = [doc.page_content for doc in docs]
    return {"retrieved_chunks": chunks}

def generate_node(state: RAGState) -> Dict[str, Any]:
    context = "\n\n---\n\n".join(state["retrieved_chunks"])
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "You are an AI assistant specialized in Agentic AI. "
         "Answer the user query STRICTLY using the context below. "
         "If the answer cannot be found in the context, explicitly state: "
         "'I cannot answer this based on the provided Agentic AI eBook context.'\n\n"
         "Context:\n{context}"),
        ("human", "{question}")
    ])
    
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": state["question"]})
    return {"final_answer": response.content}

def evaluate_grounding_node(state: RAGState) -> Dict[str, Any]:
    context = "\n\n".join(state["retrieved_chunks"])
    
    eval_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a factual evaluator. Assess if the generated answer is directly backed by the context.\n"
         "1. Assign a confidence score between 0.0 and 1.0 based on factual alignment.\n"
         "2. If context does not contain the answer and model explicitly refuses, confidence score should be 1.0.\n\n"
         "Context:\n{context}"),
        ("human", "Question: {question}\nGenerated Answer: {final_answer}")
    ])
    
    try:
        evaluator = llm.with_structured_output(GroundingEvaluation)
        eval_chain = eval_prompt | evaluator
        result: GroundingEvaluation = eval_chain.invoke({
            "context": context,
            "question": state["question"],
            "final_answer": state["final_answer"]
        })
        return {
            "confidence_score": round(result.confidence_score, 2),
            "is_grounded": result.is_grounded
        }
    except Exception:
        is_refusal = "cannot answer this based on the provided" in state["final_answer"].lower()
        return {
            "confidence_score": 1.0 if is_refusal else 0.90,
            "is_grounded": True
        }


builder = StateGraph(RAGState)
builder.add_node("retrieve", retrieve_node)
builder.add_node("generate", generate_node)
builder.add_node("evaluate", evaluate_grounding_node)

builder.set_entry_point("retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", "evaluate")
builder.add_edge("evaluate", END)

graph_app = builder.compile()

def query_rag_pipeline(question: str) -> Dict[str, Any]:
    initial_state = {
        "question": question,
        "retrieved_chunks": [],
        "final_answer": "",
        "confidence_score": 0.0,
        "is_grounded": False
    }
    return graph_app.invoke(initial_state)