import streamlit as st, tempfile, os, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="Chat With Any Book", page_icon="📚", layout="centered")
st.markdown("""<style>
.stApp { background-color: white !important; }
* { color: black !important; }
</style>
<h1 style="color:black; text-align:center;">📚 Chat With Any Book</h1>
<p style="color:black; text-align:center; font-weight:bold;">Upload • Ask • Get Page Number • FREE AI</p>
<hr>
""", unsafe_allow_html=True)

for k,v in [("chunks",None),("vec",None),("mat",None),("msgs",[]),("name",None),("pages",0)]:
    if k not in st.session_state: st.session_state[k]=v

if not st.session_state.chunks:
    st.markdown("### Step 1: Upload Your Book")
    f = st.file_uploader("Choose a PDF", type=["pdf"])
    if f and st.button("OPEN THIS BOOK"):
        with st.spinner("Reading book..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as t: t.write(f.getvalue()); p=t.name
            docs = PyPDFLoader(p).load(); os.remove(p)
            chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(docs)
            vec = TfidfVectorizer(max_features=8000, stop_words='english')
            st.session_state.chunks=chunks; st.session_state.vec=vec; st.session_state.mat=vec.fit_transform([c.page_content for c in chunks])
            st.session_state.name=f.name; st.session_state.pages=len(docs)
            st.rerun()
else:
    st.success(f"Reading: {st.session_state.name} | {st.session_state.pages} Pages")
    if st.button("Close Book"): st.session_state.chunks=None; st.session_state.msgs=[]; st.rerun()
    for m in st.session_state.msgs:
        st.markdown(f"<div style='background:#F0F0F0; padding:12px; border-radius:10px; margin:8px 0; color:black;'><b>{'You:' if m['role']=='user' else 'Book:'}</b> {m['content']}<br><small>{m.get('pages','')}</small></div>", unsafe_allow_html=True)
    if q := st.chat_input("Ask about this book..."):
        st.session_state.msgs.append({"role":"user","content":q})
        scores = cosine_similarity(st.session_state.vec.transform([q]), st.session_state.mat)[0]
        docs = [st.session_state.chunks[i] for i in np.argsort(scores)[::-1][:5]]
        ctx = "\n\n".join([f"[Page {d.metadata.get('page',0)+1}] {d.page_content}" for d in docs])
        pages = ", ".join(sorted(set([f"Page {d.metadata.get('page',0)+1}" for d in docs])))
        prompt = ChatPromptTemplate.from_template("Answer ONLY from context.\nContext:\n{context}\nQ: {question}\nAnswer simple:")
        llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0, google_api_key=st.secrets["GEMINI_API_KEY"])
        ans = (prompt | llm | StrOutputParser()).invoke({"context":ctx,"question":q})
        st.session_state.msgs.append({"role":"assistant","content":ans,"pages":pages}); st.rerun()
