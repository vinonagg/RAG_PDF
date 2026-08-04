import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI

from langchain_community.vectorstores import FAISS

from langchain.chains import RetrievalQA

# --------------------------------------------------
# Load Environment Variables
# --------------------------------------------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    st.error("OPENAI_API_KEY not found in .env file")
    st.stop()

# --------------------------------------------------
# Streamlit Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="RAG PDF Chat",
    page_icon="📄",
    layout="wide"
)

st.title("📄 RAG PDF Chat")
st.write("Upload a PDF and ask questions about its content.")

# --------------------------------------------------
# Upload PDF
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)

if uploaded_file is not None:

    with st.spinner("Processing PDF..."):

        # Save uploaded PDF temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            pdf_path = tmp_file.name

        # Load PDF
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        # Split PDF into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        docs = splitter.split_documents(documents)

        # Create Embeddings
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small"
        )

        # Create FAISS Vector Store
        vectorstore = FAISS.from_documents(
            docs,
            embeddings
        )

        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 3}
        )

        # Create LLM
        llm = ChatOpenAI(
            model="gpt-4.1-mini",
            temperature=0
        )

        # Retrieval QA Chain
        qa = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            chain_type="stuff",
            return_source_documents=True
        )

    st.success("✅ PDF processed successfully!")

    st.divider()

    question = st.text_input(
        "Ask a question about the uploaded PDF"
    )

    if question:

        with st.spinner("Searching..."):

            result = qa.invoke(
                {"query": question}
            )

        st.subheader("Answer")

        st.write(result["result"])

        st.divider()

        st.subheader("Retrieved Chunks")

        for i, doc in enumerate(result["source_documents"], start=1):

            with st.expander(f"Chunk {i}"):

                st.write(doc.page_content)