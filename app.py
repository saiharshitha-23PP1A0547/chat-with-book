import streamlit as st, tempfile, os, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="Chat With Any Book", page_icon="📚", layout="centered")
st.markdown("""<style>
p,div,span,label,h2,h3{color:#3E2723 !important;}
.stApp{background:#FDF6E9;}
.header{background:#3E2723;padding:25px;border-radius:15px;text-align:center;border-bottom:6px solid #D4A017;}
.header h1{color:#FFD700 !important;font-size:32px !important;}
.header p{color:#FFE0B2 !important;}
.user{background:#6D4C41;color:white !important;padding:10px;border-radius:15px;margin:8px 0 8px 15%;text-align:right;}
.ai{background:white;color:#3E2723 !important;padding:12px;border-radius:15px;margin:8px 15% 8px 0;border-left:4px solid #D4A017;}
</style><div class="header"><h1>📚 Chat With Any Book</h1><p>Upload • Ask • Get Page Number</p></div>""", unsafe_allow_html=True)

for k,v in [("chunks",None),("vec",None),("mat",None),("msgs",[]),("name",None),("pages",0)]: 
    if k not in st.session_state: st.session_state[k]=v

if not st.session_state.chunks:
    st.markdown("### 📂 Step 1: Upload Your Book")
    f = st.file_uploader("Choose a PDF", type=["pdf"])
    if f and st.button("✨ OPEN THIS BOOK"):
        with st.spinner("Reading book..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as t: t.write(f.getvalue()); p=t.name
            docs = PyPDFLoader(p).load(); os.remove(p)
            chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(docs)
            vec = TfidfVectorizer(max_features=8000, stop_words='english')
            st.session_state.chunks=chunks; st.session_state.vec=vec; st.session_state.mat=vec.fit_transform([c.page_content for c in chunks])
            st.session_state.name=f.name; st.session_state.pages=len(docs)
            st.rerun()
else:
    st.success(f"📕 Reading: {st.session_state.name} | {st.session_state.pages} Pages")
    if st.button("🗑️ Close Book"): st.session_state.chunks=None; st.session_state.msgs=[]; st.rerun()
    for m in st.session_state.msgs:
        st.markdown(f'<div class="{ "user" if m["role"]=="user" else "ai"}">{m["content"]}<br><small>📍 {m.get("pages","")}</small></div>', unsafe_allow_html=True)
    if q := st.chat_input("Ask about this book..."):
        st.session_state.msgs.append({"role":"user","content":q})
        scores = cosine_similarity(st.session_state.vec.transform([q]), st.session_state.mat)[0]
        docs = [st.session_state.chunks[i] for i in np.argsort(scores)[::-1][:5]]
        ctx = "\n\n".join([f"[Page {d.metadata.get('page',0)+1}] {d.page_content}" for d in docs])
        pages = ", ".join(sorted(set([f"Page {d.metadata.get('page',0)+1}" for d in docs])))
        prompt = ChatPromptTemplate.from_template("Answer ONLY from context.\nContext:\n{context}\nQ: {question}\nAnswer simple:")
        # FIXED MODEL HERE - llama-3.1-8b-instant
        llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0, groq_api_key=st.secrets["GROQ_API_KEY"])
        ans = (prompt | llm | StrOutputParser()).invoke({"context":ctx,"question":q})
        st.session_state.msgs.append({"role":"assistant","content":ans,"pages":pages}); st.rerun()
