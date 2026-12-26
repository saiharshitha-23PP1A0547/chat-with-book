import streamlit as st
import tempfile
import os
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="Chat With Any Book", page_icon="📚", layout="centered")

st.markdown("""
<style>
    .stApp { background: #FDF6E9; }
    .library-header {
        background: linear-gradient(135deg, #3E2723 0%, #6D4C41 50%, #8D6E63 100%);
        padding: 28px 20px 22px 20px; border-radius: 18px; text-align: center; color: white;
        margin-bottom: 20px; border-bottom: 6px solid #D4A017;
    }
    .library-header h1 { color: #FFD700 !important; font-size: 36px !important; font-weight: 900 !important; text-shadow: 2px 2px 4px black; margin: 0 !important; }
    .library-header p { color: #FFE0B2 !important; font-size: 14px !important; margin-top: 8px !important; }
    .user-bubble { background: #6D4C41; color: white; padding: 12px 16px; border-radius: 18px 18px 4px 18px; margin: 8px 0 8px 15%; text-align: right; }
    .ai-bubble { background: white; color: #3E2723; padding: 14px 16px; border-radius: 18px 18px 18px 4px; margin: 8px 15% 8px 0; border-left: 4px solid #D4A017; box-shadow: 0 2px 10px rgba(0,0,0,0.08); }
    .page-badge { background: #FFF3E0; color: #E65100; font-size: 12px; padding: 4px 10px; border-radius: 20px; font-weight: 600; display: inline-block; margin-top: 8px; border: 1px solid #FFCC80; }
    .home-card { background: white; padding: 16px; border-radius: 14px; border: 1px solid #D7CCC8; text-align: center; height: 190px !important; display: flex !important; flex-direction: column !important; justify-content: center !important; align-items: center !important; }
    .home-card h3 { font-size: 20px !important; margin: 8px 0 6px 0 !important; color: #3E2723 !important; }
    .home-card p { font-size: 14px !important; color: #6D4C41 !important; margin: 0 !important; }
    .stButton button { background: #D4A017 !important; color: #3E2723 !important; font-weight: 700 !important; border-radius: 12px !important; width: 100%; padding: 12px !important; font-size: 16px !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="library-header">
    <div style="font-size:50px;">📚</div>
    <h1>Chat With Any Book</h1>
    <p>Upload any book • Ask anything • Get answers with Page Number</p>
</div>
""", unsafe_allow_html=True)

if "chunks" not in st.session_state: st.session_state.chunks = None
if "vectorizer" not in st.session_state: st.session_state.vectorizer = None
if "tfidf_matrix" not in st.session_state: st.session_state.tfidf_matrix = None
if "messages" not in st.session_state: st.session_state.messages = []
if "book_name" not in st.session_state: st.session_state.book_name = None
if "total_pages" not in st.session_state: st.session_state.total_pages = 0

def search_book(question, top_k=5):
    q_vec = st.session_state.vectorizer.transform([question])
    scores = cosine_similarity(q_vec, st.session_state.tfidf_matrix)[0]
    top_idx = np.argsort(scores)[::-1][:top_k]
    results = []
    for i in top_idx:
        results.append(st.session_state.chunks[i])
    return results

if not st.session_state.chunks:
    st.markdown("### 📂 Step 1: Upload Your Book")
    uploaded_file = st.file_uploader("Choose a PDF book from your phone", type=["pdf"])
    if uploaded_file:
        st.info(f"Selected: **{uploaded_file.name}**")
        if st.button("✨ OPEN THIS BOOK"):
            with st.spinner("📖 Reading your book... Please wait..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                try:
                    loader = PyPDFLoader(tmp_path)
                    docs = loader.load()
                    if not docs or sum(len(d.page_content.strip()) for d in docs) == 0:
                        st.error("This PDF has no readable text (scanned images). Try another PDF.")
                        st.stop()
                    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
                    chunks = splitter.split_documents(docs)
                    texts = [c.page_content for c in chunks]
                    vectorizer = TfidfVectorizer(max_features=8000, stop_words='english')
                    tfidf_matrix = vectorizer.fit_transform(texts)
                    st.session_state.chunks = chunks
                    st.session_state.vectorizer = vectorizer
                    st.session_state.tfidf_matrix = tfidf_matrix
                    st.session_state.book_name = uploaded_file.name
                    st.session_state.total_pages = len(docs)
                    st.session_state.messages = []
                except Exception as e:
                    st.error(f"Error: {e}")
                finally:
                    if os.path.exists(tmp_path): os.remove(tmp_path)
                st.rerun()
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1: st.markdown('<div class="home-card"><div style="font-size:35px;">📄</div><h3>1. Upload</h3><p>Any PDF book, notes, or research paper</p></div>', unsafe_allow_html=True)
    with col2: st.markdown('<div class="home-card"><div style="font-size:35px;">💬</div><h3>2. Ask</h3><p>Ask in simple English like talking to a teacher</p></div>', unsafe_allow_html=True)
    with col3: st.markdown('<div class="home-card"><div style="font-size:35px;">📍</div><h3>3. Get Page No.</h3><p>Every answer shows which page it came from</p></div>', unsafe_allow_html=True)

else:
    st.success(f"📕 Now Reading: **{st.session_state.book_name}** | {st.session_state.total_pages} Pages")
    if st.button("🗑️ Close Book & Upload New One"):
        st.session_state.chunks = None
        st.session_state.messages = []
        st.session_state.book_name = None
        st.rerun()
    st.markdown("---")
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="user-bubble">🙋 {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="ai-bubble">📚 {msg["content"]}<br><span class="page-badge">📍 {msg.get("pages","")}</span></div>', unsafe_allow_html=True)
    if question := st.chat_input("Ask about this book..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.spinner("🔍 Searching in book..."):
            docs = search_book(question)
            context = "\n\n".join([f"[Page {d.metadata.get('page', 0)+1}] {d.page_content}" for d in docs])
            pages = ", ".join(sorted(set([f"Page {d.metadata.get('page', 0)+1}" for d in docs])))
            prompt = ChatPromptTemplate.from_template("You are a helpful librarian. Answer ONLY from the book context below. If answer is not in context, say 'Not found in this book.'\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer in simple, clear English:")
            llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, groq_api_key=st.secrets["GROQ_API_KEY"])
            chain = prompt | llm | StrOutputParser()
            answer = chain.invoke({"context": context, "question": question})
            st.session_state.messages.append({"role": "assistant", "content": answer, "pages": pages})
            st.rerun()
