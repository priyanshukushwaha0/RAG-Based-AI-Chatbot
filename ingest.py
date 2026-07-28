import os
import glob
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

DATA_DIR = "./data"
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "agentic-ai-ebook-groq")

def run_ingestion():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created directory '{DATA_DIR}'. Please copy your PDF file(s) into it and re-run.")
        return

    pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in '{DATA_DIR}'. Please upload 'Ebook-Agentic-AI.pdf' into '{DATA_DIR}' and re-run.")
        return

    print(f"Found {len(pdf_files)} PDF file(s) in '{DATA_DIR}': {[os.path.basename(f) for f in pdf_files]}")

    print("Reading local PDF files...")
    loader = PyPDFDirectoryLoader(DATA_DIR)
    docs = loader.load()
    print(f"Successfully loaded {len(docs)} pages.")

    print("Chunking text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    chunks = text_splitter.split_documents(docs)
    print(f"Created {len(chunks)} text chunks.")

    print("Initializing HuggingFace Embeddings (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    embedding_dimension = 384 

    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if INDEX_NAME in existing_indexes:
        index_info = pc.describe_index(INDEX_NAME)
        if index_info.dimension != embedding_dimension:
            print(f"Dimension Mismatch Detected! Index '{INDEX_NAME}' is {index_info.dimension}-dim, but model requires {embedding_dimension}-dim.")
            print(f"Deleting old index '{INDEX_NAME}'...")
            pc.delete_index(INDEX_NAME)
            time.sleep(5)  
            existing_indexes.remove(INDEX_NAME)

    if INDEX_NAME not in existing_indexes:
        print(f"Creating fresh Pinecone index: '{INDEX_NAME}' (Dimension: {embedding_dimension})...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        print("Waiting for index initialization...")
        time.sleep(10)

    
    print("Upserting vector embeddings to Pinecone...")
    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=INDEX_NAME
    )
    print("Ingestion complete! Chunks successfully stored in Pinecone.")

if __name__ == "__main__":
    run_ingestion()