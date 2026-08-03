## RAG-Based-AI-Chatbot

 A Retrieval-Augmented Generation (RAG) chatbot that answers questions strictly from an Agentic AI eBook PDF. The project uses LangGraph for workflow orchestration, Pinecone as the vector database, Hugging Face Sentence Transformers for embeddings, Groq Llama 3 as the Large Language Model, FastAPI for the backend API, and Streamlit for an interactive chat interface.

The system ensures that responses are grounded only in the uploaded PDF, reducing hallucinations by retrieving relevant document chunks before generating answers.

---

## Features

- PDF document ingestion
- Automatic text chunking using Recursive Character Text Splitter
- Embedding generation using Hugging Face Sentence Transformers
- Pinecone vector database integration
- Retrieval-Augmented Generation (RAG) pipeline using LangGraph
- Grounded responses based only on the uploaded PDF, Confidence score for each generated response
- Interactive Streamlit chat interface, Modular and production-ready project structure


---

## Technologies Used

- Python
- LangChain
- LangGraph
- FastAPI
- sentence-transformers/all-MiniLM-L6-v2
- Pinecone
- Streamlit
- Groq Llama 3
- RAG (Retrieval-Augmented Generation)

---

## How to Run the Project

1. **Clone the repository**
   ```bash
   git clone https://github.com/priyanshukushwaha0/RAG-Based AI Chatbot.git
   cd RAG-Based AI Chatbot
   
2. Create a virtual environment --> python -m venv venv

3. Create a .env file -->

 - PINECONE_API_KEY = YOUR_PINECONE_API_KEY
 - PINECONE_INDEX_NAME = agentic-ai-ebook-groq
 - GROQ_API_KEY = YOUR_GROQ_API_KEY
 - GROQ_MODEL = llama-3.3-70b-versatile

5. Install dependencies --> pip install -r requirements.txt

   Run the Streamlit app --> python -m streamlit run bot.py


## File Structure

    RAG-Based AI Chatbot
          ├── bot.py                        # Streamlit UI
          ├── main.py                       # FastAPI Backend
          ├── rag_graph.py                  # LangGraph RAG Pipeline
          ├── ingest.py                     # PDF Ingestion Script
          ├── requirements.txt              # Python dependencies
          ├── README.md                     # Project description
          ├── data/
               └── Ebook-Agentic-AI.pdf


## Project Architecture


                    PDF Document
                          │
                          ▼
                PDF Loader (PyPDF)
                          │
                          ▼
                 Text Chunking
      (RecursiveCharacterTextSplitter)
                          │
                          ▼
            HuggingFace Embeddings
    (sentence-transformers/all-MiniLM-L6-v2)
                          │
                          ▼
                Pinecone Vector Store
                          │
                          ▼
                   User Question
                          │
                          ▼
              LangGraph RAG Pipeline
          ┌───────────────────────────┐
          │ Retrieve Relevant Chunks  │
          │ Generate Answer (Groq)    │
          │ Grounding Evaluation       │
          └───────────────────────────┘
                          │
                          ▼
                FastAPI REST Endpoint
                          │
                          ▼
                  Streamlit Chat UI
