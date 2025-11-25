import streamlit as st
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import tempfile
import os

# ---------------- UI CONFIG -----------------
st.set_page_config(page_title="RAG AI Business Chat", page_icon="🦾", layout="wide")
st.title("🦾 Lightweight RAG Business Chatbot (Optimized for 8GB RAM)")

st.sidebar.header("📁 Upload Documents")
uploaded_files = st.sidebar.file_uploader(
    "Upload Excel, CSV, TXT, or PDF files",
    type=['csv', 'xlsx', 'xls', 'txt', 'pdf'],
    accept_multiple_files=True
)

# Restrict models to light ones
model_name = st.sidebar.selectbox(
    "Ollama model",
    options=["phi3-cpu", "tinyllama", "phi3", "mistral"],  # phi3-cpu runs on RAM only
    index=0  # phi3-cpu default (uses RAM, not GPU)
)

st.markdown("""
### ⚡ Fast RAG Mode Enabled  
Uploads are chunked conservatively and processed using lightweight embeddings  
to avoid RAM spikes on small laptops.  
**Note:** `phi3-cpu` runs on your RAM (no GPU needed).
""")

# ---------------- SAVE UPLOADED FILES -----------------
def save_uploaded_files(files):
    temp_dir = tempfile.mkdtemp()
    for f in files:
        file_path = os.path.join(temp_dir, f.name)
        with open(file_path, "wb") as out:
            out.write(f.read())
    return temp_dir

docs_dir = save_uploaded_files(uploaded_files) if uploaded_files else None

# ---------------- SETTINGS OPTIMIZED FOR 8GB RAM -----------------
Settings.chunk_size = 512
Settings.chunk_overlap = 50

# very small + fast embedding model
embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

# ---------------- LOAD DOCUMENTS SAFELY -----------------
def build_index(folder):
    if not folder or not os.listdir(folder):
        return None, "Please upload at least one supported document."

    try:
        # faster, more stable loader
        docs = SimpleDirectoryReader(
            input_dir=folder,
            required_exts=[".txt", ".csv", ".xlsx", ".xls", ".pdf"]
        ).load_data()

        index = VectorStoreIndex.from_documents(
            docs, embed_model=embed_model
        )
        return index, None

    except Exception as e:
        return None, f"Document loading error: {e}"

index, error = build_index(docs_dir)
if error:
    st.error(error)
    st.stop()

# ---------------- LLM ENGINE -----------------
# Use smaller context to fit in 4GB VRAM GPU
llm = Ollama(
    model=model_name, 
    request_timeout=120,
    context_window=2048,  # Smaller context to reduce VRAM
    additional_kwargs={"num_ctx": 2048, "num_gpu": 0}  # Force CPU mode
)

query_engine = index.as_query_engine(
    llm=llm,
    embed_model=embed_model,
    similarity_top_k=2  # Reduced from 3
)

# ---------------- CHAT UI -----------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for turn in st.session_state.chat_history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

query = st.chat_input("Ask a business question...")

if query:
    st.session_state.chat_history.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.spinner("Searching documents..."):
        try:
            answer = query_engine.query(query)
            output = str(answer)
        except Exception as e:
            output = f"❌ Error: {e}"

        st.session_state.chat_history.append({"role": "assistant", "content": output})

    st.rerun()

# ---------------- CLEAR CHAT -----------------
st.markdown("---")
if st.button("🗑️ Clear chat"):
    st.session_state.chat_history = []
    st.rerun()
