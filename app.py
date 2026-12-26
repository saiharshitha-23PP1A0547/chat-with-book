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

st.set_page_config(
    page_title="Chat With Any Book",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=Inter:wght@400;500;600&display=swap');
    
    .stApp { background: #FDF6E9; }
    h1, h2, h3 { font-family: 'Playfair Display', serif !important; color: #3E2723 !important; }
    p, div, span, label { font-family: 'Inter', sans-serif !important; }
    
    .library-header {
        background: linear-gradient(135deg, #3E2723 0%, #6D4C41 50%, #8D6E63 100%);
        padding: 30px 30px 25px 30px;
        border-radius: 18px;
        text-align: center;
        color: white;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        margin-bottom: 20px;
        border-bottom: 6px solid #D4A017;
    }
    .library-header h1 { color: white !important; font-size: 42px !important; margin: 0 !important; }
    .library-header p { color: #FFE0B2 !important; font-size: 16px !important; margin-top: 8px !important; }
    
    [data-testid="stSidebar"] { background: #4E342E !important; }
    [data-testid="stSidebar"] * { color: #FFE0B2 !important; }
    [data-testid="stSidebar"] .stButton button {
        background: #D4A017 !important; color: #3E2723 !important;
        font-weight: 700 !important; border-radius: 12px !important; width: 100%;
    }
    
    .user-bubble {
        background: #6D4C41; color: white;
        padding: 12px 16px; border-radius: 18px 18px 4px 18px;
        margin: 8px 0 8px 20%; text-align: right;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    .ai-bubble {
        background: white; color: #3E2723;
        padding: 14px 16px; border-radius: 18px 18px 18px 4px;
        margin: 8px 20% 8px 0; border-left: 4px solid #D4A017;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
    }
    .page-badge {
        background: #FFF3E0; color: #E65100; font-size: 12px;
        padding: 4px 10px; border-radius: 20px; font-weight: 600;
        display: inline-block; margin-top: 8px; border: 1px solid #FFCC80;
    }
    .book-card {
        background: white; padding: 16px; border-radius: 14px;
        border: 1px solid #D7CCC8; text-align: center;
    }
    /* FIXED - All 3 Home Cards Same Size */
    .home-card {
        background: white; padding: 16px; border-radius: 14px;
        border: 1px solid #D7CCC8; text-align: center;
        height: 190px !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
        align-items: center !important;
    }
    .home-card h3 { font-size: 20px !important; margin: 8px 0 6px 0 !important; }
    .home-card p { font-size: 14px !important; color: #6D4C41 !important; margin: 0 !important; line-height: 1.4 !important; }
    .stChatInput { border-radius: 20px !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="library-header">
    <div style="font-size:50px;">📚</div>
    <h1>Chat With Any Book</h1>
    <p>Upload any book • Ask anything • Get answers with Page Number • No Storage</p>
</div>
""", unsafe_allow_html=True)

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "book_name" not in st.session_state:
    st.session_state.book_name = None
if "total_pages" not in st.session_state:
    st.session_state.total_pages = 0

with st.sidebar:
    st.markdown("### 📖 My Library")
    st.markdown("---")
    uploaded_file = st.file_uploader("📂 Drop your Book here", type=["pdf"])
    
    if uploaded_file and st.button("✨ Open This Book"):
        with st.spinner("📖 Reading your book..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
            try:
                loader = PyPDFLoader(tmp_path)
                docs = loader.load()
                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
                chunks = splitter.split_documents(docs)
                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                vectorstore = FAISS.from_documents(chunks, embeddings)
                st.session_state.vectorstore = vectorstore
                st.session_state.book_name = uploaded_file.name
                st.session_state.total_pages = len(docs)
                st.session_state.messages = []
                st.success("Book is ready!")
            finally:
                os.remove(tmp_path)
            st.rerun()

    if st.session_state.book_name:
        st.markdown(f"""
        <div class="book-card">
            <div style="font-size:40px;">📕</div>
            <b>{st.session_state.book_name}</b><br>
            <span style="color:#6D4C41;">{st.session_state.total_pages} Pages • Ready</span>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")
        if st.button("🗑️ Close Book & Clear Memory"):
            st.session_state.vectorstore = None
            st.session_state.messages = []
            st.session_state.book_name = None
            st.rerun()
    else:
        st.info("No book opened yet.\nUpload a PDF to start chatting.")
        st.markdown("**How it works:**\n1. Upload PDF\n2. We read it in RAM only\n3. Ask questions\n4. Close tab = Everything deleted")

if not st.session_state.vectorstore:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="home-card"><div style="font-size:35px;">📄</div><h3>1. Upload</h3><p>Any PDF book, notes, or research paper</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="home-card"><div style="font-size:35px;">💬</div><h3>2. Ask</h3><p>Ask in simple English like talking to a teacher</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="home-card"><div style="font-size:35px;">📍</div><h3>3. Get Page No.</h3><p>Every answer shows which page it came from</p></div>', unsafe_allow_html=True)
    st.markdown("<br><p style='text-align:center; color:#8D6E63;'>👈 Upload a book from the left Library to begin</p>", unsafe_allow_html=True)
else:
    st.markdown(f"### 📕 Now Reading: **{st.session_state.book_name}**")
    st.markdown("---")
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="user-bubble">🙋 {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="ai-bubble">📚 {msg["content"]}<br><span class="page-badge">📍 {msg.get("pages","")}</span></div>', unsafe_allow_html=True)

    if question := st.chat_input("Ask about this book... e.g. What is the main idea?"):
        st.session_state.messages.append({"role": "user", "content": question})
        st.markdown(f'<div class="user-bubble">🙋 {question}</div>', unsafe_allow_html=True)
        with st.spinner("🔍 Searching in book..."):
            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 5})
            docs = retriever.invoke(question)
            context = "\n\n".join([f"[Page {d.metadata.get('page', 0)+1}] {d.page_content}" for d in docs])
            pages = ", ".join(sorted(set([f"Page {d.metadata.get('page', 0)+1}" for d in docs])))
            prompt = ChatPromptTemplate.from_template(
                "You are a helpful librarian. Answer ONLY from the book context below. "
                "If answer is not in context, say 'Not found in this book.'\n\n"
                "Context:\n{context}\n\nQuestion: {question}\nAnswer in simple, clear English:"
            )
            llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, groq_api_key=st.secrets["GROQ_API_KEY"])
            chain = prompt | llm | StrOutputParser()
            answer = chain.invoke({"context": context, "question": question})
            st.session_state.messages.append({"role": "assistant", "content": answer, "pages": pages})
            st.markdown(f'<div class="ai-bubble">📚 {answer}<br><span class="page-badge">📍 Sources: {pages}</span></div>', unsafe_allow_html=True)
