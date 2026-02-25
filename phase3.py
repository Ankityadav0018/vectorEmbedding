# =========================
# Phase 1: Base Libraries
# =========================

from dotenv import load_dotenv
load_dotenv()

import os
import warnings
import logging
import streamlit as st

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

# =========================
# Phase 2: LLM (GROQ)
# =========================
from langchain_groq import ChatGroq

# =========================
# Phase 3: RAG Components
# =========================
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# =========================
# Streamlit UI
# =========================
st.title("📄 Ask PDF Chatbot (Groq + RAG)")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).markdown(msg["content"])

# =========================
# Load & Index PDF (Cached)
# =========================
@st.cache_resource
def load_and_process_pdf():
    pdf_path = "Paper-on-DSA.pdf"

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(documents)
    
    # Extract text from chunks
    texts = [chunk.page_content for chunk in chunks]
    
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(texts)
    
    return texts, vectorizer, tfidf_matrix

def retrieve_relevant_docs(query, texts, vectorizer, tfidf_matrix, k=3):
    # Transform query to TF-IDF vector
    query_vec = vectorizer.transform([query])
    
    # Calculate cosine similarity
    similarities = cosine_similarity(query_vec, tfidf_matrix)[0]
    
    # Get top k most similar documents
    top_indices = np.argsort(similarities)[-k:][::-1]
    
    relevant_texts = [texts[i] for i in top_indices]
    return relevant_texts

# =========================
# Chat Input
# =========================
prompt = st.chat_input("Ask something from the PDF...")

if prompt:
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    try:
        texts, vectorizer, tfidf_matrix = load_and_process_pdf()
        
        # Retrieve relevant documents
        relevant_docs = retrieve_relevant_docs(prompt, texts, vectorizer, tfidf_matrix, k=3)
        
        # Combine the retrieved documents
        context = "\n\n".join(relevant_docs)

        llm = ChatGroq(
            groq_api_key=os.environ.get("GROQ_API_KEY"),
            model = "llama-3.1-8b-instant",
            temperature=0
        )
        
        # Create a prompt and get the answer
        qa_prompt = f"""Answer the question based on the following context from a PDF document:

Context: {context}

Question: {prompt}

Answer:"""
        
        answer = llm.invoke(qa_prompt).content

        st.chat_message("assistant").markdown(answer)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

    except Exception as e:
        st.error(f"❌ Error: {e}")
