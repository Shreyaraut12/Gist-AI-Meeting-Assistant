import streamlit as st
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

EMBEDDING_MODEL  = "all-MiniLM-L6-v2"

@st.cache_resource(show_spinner="Loading meeting search model...")
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name = EMBEDDING_MODEL,
        model_kwargs = {"device" : 'cpu'}
    )

def build_vector_store(
    transcript: str,
    session_id: str = "local",
    chunk_size: int = 1000,
    chunk_overlap: int = 180,
) -> Chroma:
    print("Building vector Store")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_text(transcript)

    docs = [
        Document(page_content=chunk, metadata = {'chunk_index' : i})
        for i,chunk in enumerate(chunks)
    ]

    embeddings = get_embeddings()
    # Unique in-memory collections keep one visitor's transcript out of another's RAG index.
    vector_store = Chroma.from_documents(
        documents= docs,
        embedding=embeddings,
        collection_name=f"meeting_{session_id[:32]}",
    )

    return vector_store



def load_vector_store(session_id: str = "local") -> Chroma:
    embeddings = get_embeddings()
    vector_store = Chroma(
        collection_name=f"meeting_{session_id[:32]}",
        embedding_function= embeddings,
    )

    return vector_store

def get_retriever(vector_store: Chroma, k: int = 8):
    return vector_store.as_retriever(
        search_type = 'similarity',
        search_kwargs = {"k":k}
    )

