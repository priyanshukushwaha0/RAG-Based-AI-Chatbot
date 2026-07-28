import streamlit as st
from rag_graph import query_rag_pipeline

st.set_page_config(page_title="Agentic AI Assistant", page_icon=" ", layout="wide")

st.title("RAG_Based Agentic AI Chatbot")
st.caption("Powered by LangGraph, Groq Llama 3, Pinecone & HuggingFace Embeddings")


if "messages" not in st.session_state:
    st.session_state.messages = []


with st.sidebar:
    st.header("Configuration")
    st.success("Knowledge Source: `./data` PDF Folder")
    st.info("Engine: Groq (`llama-3.3-70b-versatile`)")
    st.markdown("---")
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "metadata" in message:
            meta = message["metadata"]
            st.metric(label="Confidence Score", value=f"{meta['confidence_score'] * 100:.0f}%")
            with st.expander("View Context Chunks"):
                for idx, chunk in enumerate(meta["chunks"], 1):
                    st.markdown(f"**Chunk {idx}:**")
                    st.text(chunk)


if prompt := st.chat_input("Ask a question about Agentic AI..."):
    
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    
    with st.chat_message("assistant"):
        with st.spinner("Executing LangGraph RAG workflow..."):
            try:
                
                result = query_rag_pipeline(prompt)
                
                answer = result["final_answer"]
                score = result["confidence_score"]
                chunks = result["retrieved_chunks"]

                
                st.markdown(answer)
                st.metric(label="Confidence Score", value=f"{score * 100:.0f}%")
                
                with st.expander("View Context Chunks"):
                    for idx, chunk in enumerate(chunks, 1):
                        st.markdown(f"**Chunk {idx}:**")
                        st.text(chunk)

                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "metadata": {"confidence_score": score, "chunks": chunks}
                })
            except Exception as e:
                st.error(f"Execution Error: {e}")