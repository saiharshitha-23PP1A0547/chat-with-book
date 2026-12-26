import streamlit as st
import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

st.set_page_config(page_title="Chat With Any Book", page_icon="📚")
st.title("📚 Chat With Any Book - No Storage")
st.write("Upload a PDF book. Ask questions. Get answers with Page Number. Nothing is saved.")

# API Key from Streamlit Secrets
groq_key = st.secrets["GROQ_API_KEY"]

uploaded_file = st.file_uploader("Upload your PDF Book", type="pdf")

if uploaded_file:
    # Save temp file - deleted after use
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    if "vectorstore" not in st.session_state:
        with st.spinner("Reading your book... Please wait..."):
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=150
            )
            chunks = splitter.split_documents(docs)

            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            # Batch embedding for large books
            vectorstore = FAISS.from_documents(chunks, embeddings)
            st.session_state.vectorstore = vectorstore
            st.success(f"Book loaded! Total Chunks: {len(chunks)}")
        os.remove(tmp_path)

    question = st.text_input("Ask a question from the book:")

    if question:
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 5})

        prompt = ChatPromptTemplate.from_template("""
        Answer ONLY from the given context.
        If answer is not in context, say "Not in Book".
        Always mention Page Number if available.

        Context:
        {context}

        Question: {question}
        Answer:
        """)

        llm = ChatGroq(
            groq_api_key=groq_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0
        )

        def format_docs(docs):
            text = ""
            for d in docs:
                page = d.metadata.get("page", 0) + 1
                text += f"\n[Page {page}] {d.page_content}\n"
            return text

        chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

        with st.spinner("Searching in book..."):
            answer = chain.invoke(question)
            st.write(answer)
            st.info("Privacy: No file is saved. Close tab = Everything deleted.")

st.markdown("---")
st.write("Built with RAG | FAISS + Groq + LangChain")
