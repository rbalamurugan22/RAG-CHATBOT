"""
RAG Chatbot — Custom Knowledge Assistant
-----------------------------------------
Upload PDFs (notes, manuals, docs) and ask questions that get answered
ONLY from what's inside those documents (Retrieval Augmented Generation).

Pipeline:
1. INGEST   PDF -> per-page text (PyPDF2) -> chunks (LangChain splitter)
2. EMBED    each chunk -> vector (free local HuggingFace sentence-transformer)
3. STORE    vectors + text + metadata (filename, page) -> ChromaDB (persisted to disk)
4. RETRIEVE on a question -> embed the question -> pull the top-k closest chunks
5. GENERATE send question + retrieved chunks to a free LLM API (Groq or Gemini)
            with a strict "only answer from this context" instruction
6. ANSWER   return the answer + which document/page it came from
"""

import os
import shutil

from flask import Flask, request, render_template, jsonify
from dotenv import load_dotenv
import PyPDF2

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024  # 40 MB total upload cap

PERSIST_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
COLLECTION_NAME = "knowledge_base"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()  # "groq" or "gemini"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

TOP_K = 4  # how many chunks to retrieve per question
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# ---------------------------------------------------------------------------
# Embeddings + vector store (created once, reused across requests)
# ---------------------------------------------------------------------------
print("Loading local embedding model (first run downloads ~90MB, needs internet once)...")
try:
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
except Exception as e:
    print(f"Online load failed ({e}); retrying fully offline from local cache...")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=PERSIST_DIR,
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


# ---------------------------------------------------------------------------
# LLM call — swap providers via LLM_PROVIDER in .env
# ---------------------------------------------------------------------------
def build_prompt(question, context_chunks):
    context_text = "\n\n---\n\n".join(
        f"[Source: {c['source']}, page {c['page']}]\n{c['text']}" for c in context_chunks
    )
    return (
        "You are a helpful assistant that answers questions using ONLY the "
        "context provided below, which comes from the user's own uploaded "
        "documents. Follow these rules strictly:\n"
        "1. Answer only using facts present in the context.\n"
        "2. If the context does not contain the answer, reply exactly: "
        "\"I couldn't find that in the uploaded documents.\" Do not guess.\n"
        "3. Keep the answer concise and directly address the question.\n\n"
        f"CONTEXT:\n{context_text}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER:"
    )


def call_groq(prompt):
    from groq import Groq
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set in .env")
    client = Groq(api_key=GROQ_API_KEY)
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=500,
    )
    return resp.choices[0].message.content.strip()


def call_gemini(prompt):
    import google.generativeai as genai
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set in .env")
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(GEMINI_MODEL)
    resp = model.generate_content(prompt)
    return resp.text.strip()


def call_llm(prompt):
    if LLM_PROVIDER == "gemini":
        return call_gemini(prompt)
    return call_groq(prompt)  # default


# ---------------------------------------------------------------------------
# PDF ingestion helpers
# ---------------------------------------------------------------------------
def extract_pages(file_storage):
    """Return a list of (page_number, page_text) for a PDF upload."""
    reader = PyPDF2.PdfReader(file_storage)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i, text))
    return pages


def ingest_pdf(file_storage, filename):
    """Extract, chunk, and add one PDF's content to the vector store."""
    pages = extract_pages(file_storage)
    documents = []
    for page_num, page_text in pages:
        chunks = splitter.split_text(page_text)
        for chunk in chunks:
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={"source": filename, "page": page_num},
                )
            )
    if documents:
        vectorstore.add_documents(documents)
    return len(documents)


def list_indexed_sources():
    """Return the distinct filenames currently stored in the vector DB."""
    data = vectorstore.get(include=["metadatas"])
    sources = set()
    for meta in data.get("metadatas", []):
        if meta and "source" in meta:
            sources.add(meta["source"])
    return sorted(sources)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/documents", methods=["GET"])
def documents():
    return jsonify({"documents": list_indexed_sources()})


@app.route("/upload", methods=["POST"])
def upload():
    files = request.files.getlist("files")
    files = [f for f in files if f and f.filename]
    if not files:
        return jsonify({"error": "No PDF files received."}), 400

    results = []
    for f in files:
        try:
            chunk_count = ingest_pdf(f, f.filename)
            results.append({"filename": f.filename, "chunks_added": chunk_count})
        except Exception as e:
            results.append({"filename": f.filename, "error": str(e)})

    return jsonify({
        "results": results,
        "documents": list_indexed_sources(),
    })


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Question is required."}), 400

    if not list_indexed_sources():
        return jsonify({
            "answer": "No documents are uploaded yet. Upload a PDF first, then ask a question.",
            "sources": [],
        })

    hits = vectorstore.similarity_search(question, k=TOP_K)
    if not hits:
        return jsonify({
            "answer": "I couldn't find that in the uploaded documents.",
            "sources": [],
        })

    context_chunks = [
        {
            "source": h.metadata.get("source", "unknown"),
            "page": h.metadata.get("page", "?"),
            "text": h.page_content,
        }
        for h in hits
    ]

    prompt = build_prompt(question, context_chunks)

    try:
        answer = call_llm(prompt)
    except Exception as e:
        return jsonify({"error": f"LLM call failed: {e}"}), 500

    sources = [
        {
            "filename": c["source"],
            "page": c["page"],
            "snippet": c["text"][:180] + ("..." if len(c["text"]) > 180 else ""),
        }
        for c in context_chunks
    ]

    return jsonify({"answer": answer, "sources": sources})


@app.route("/reset", methods=["POST"])
def reset():
    """Wipe the vector store so you can start a fresh knowledge base."""
    global vectorstore
    try:
        vectorstore.delete_collection()
    except Exception:
        pass
    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR, ignore_errors=True)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )
    return jsonify({"status": "reset"})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
