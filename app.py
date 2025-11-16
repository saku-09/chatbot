import os
import json
import traceback
import string
from datetime import datetime
from functools import lru_cache

from flask import Flask, render_template, request, jsonify
from fuzzywuzzy import process

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaLLM

from docx import Document as DocxDocument  # ✅ DOCX Reader

from flask_limiter import Limiter
from flask_limiter.util import get_remote_address


# ================= PATHS ==================
DATA_DIR = "data"
PDF_PATH = os.path.join(DATA_DIR, "BOT DataSet.pdf")
SOP_PATH = os.path.join(DATA_DIR, "Case Summary SOP.docx")
QA_PATH = os.path.join(DATA_DIR, "bot_dataset.json")
ABBREV_PATH = os.path.join(DATA_DIR, "abbreviations.json")
CHROMA_DIR = "db_chroma"

EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama3:8b"  # ✅ faster, still good quality


# ================= FLASK APP =================
app = Flask(__name__)
limiter = Limiter(key_func=get_remote_address, default_limits=["10 per minute"])
limiter.init_app(app)


# ================ HELPERS =====================

def safe_load_json(path):
    if not os.path.exists(path): return None
    try: return json.load(open(path, "r", encoding="utf-8"))
    except: return None

def greeting():
    hr = datetime.now().hour
    if hr < 12: return "Good morning!"
    elif hr < 17: return "Good afternoon!"
    return "Good evening!"

clean_txt = lambda x: x.lower().translate(str.maketrans("", "", string.punctuation)).strip()

GREET_WORDS = set(["hi","hello","hey","hii","namaste",
"thanks","thank you","good morning","good evening","good afternoon"])


# ================ LOAD DATA ====================

ACRONYM_MAP = safe_load_json(ABBREV_PATH) or {}
ACRONYM_KEYS = list(ACRONYM_MAP.keys())

QA_DATA = safe_load_json(QA_PATH) or []
QA_QUESTIONS = [item["question"] for item in QA_DATA if isinstance(item, dict)]


# ================ VECTOR STORE =================

print("🔁 Initializing Chroma...")
embedding = SentenceTransformerEmbeddings(model_name=EMBED_MODEL)

try:
    db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding)
    db.similarity_search("test", k=1)
    print("✅ Loaded existing DB")
except:
    db = None


def build_db():
    global db
    docs = []

    # ✅ Load PDF
    if os.path.exists(PDF_PATH):
        pdf_docs = PyPDFLoader(PDF_PATH).load()
        for d in pdf_docs:
            docs.append(Document(page_content=d.page_content))
        print(f"📄 Loaded PDF pages: {len(pdf_docs)}")

    # ✅ Load DOCX SOP
    if os.path.exists(SOP_PATH):
        try:
            sop = DocxDocument(SOP_PATH)
            full = "\n".join([p.text for p in sop.paragraphs if p.text.strip()])
            splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
            chunks = splitter.split_text(full)
            docs.extend([Document(page_content=c) for c in chunks])
            print(f"📘 Loaded SOP DOCX chunks: {len(chunks)}")
        except Exception as e:
            print("⚠️ DOCX load failed:", e)

    # ✅ Embed Q&A
    for qa in QA_DATA:
        docs.append(Document(page_content=f"Q: {qa['question']}\nA: {qa['answer']}"))

    if not docs:
        print("⚠️ No documents found!")
        db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding)
        return
    
    print("🧠 Building new Chroma index...")
    db = Chroma.from_documents(docs, embedding, persist_directory=CHROMA_DIR)
    print("✅ DB Built")


build_db()


# ================ RAG LOGIC ====================

def fuzzy_choice(q, choices, t=88):
    m = process.extractOne(q.lower(), [c.lower() for c in choices])
    if m and m[1] >= t:
        return next(c for c in choices if c.lower()==m[0])
    return None


@lru_cache(maxsize=500)
def ask_rag(query):
    q = clean_txt(query)

    # ✅ Fast greeting response
    if any(q.startswith(g) for g in GREET_WORDS):
        return f"{greeting()} How may I assist you?"

    # ✅ Fast Acronym Check
    acr = process.extractOne(query.upper(), ACRONYM_KEYS)
    if acr and acr[1] > 85:
        expansion = ACRONYM_MAP.get(acr[0], "")
        if len(query.strip()) <= 4:   # For short queries like "acr", "sar"
            return expansion
        pre_answer = expansion
    else:
        pre_answer = None

    # ✅ Manual QA first
    match = fuzzy_choice(query, QA_QUESTIONS)
    if match:
        for qa in QA_DATA:
            if qa["question"].lower() == match.lower():
                return qa["answer"]

    # ✅ RAG Search (fast k=2)
    docs = db.similarity_search(query, k=2)
    context = "\n\n".join([d.page_content for d in docs])

    if not context.strip():
        return pre_answer or "Not found in dataset"

    prefix = f"Acronym Meaning: {pre_answer}\n\n" if pre_answer else ""

    prompt = f"""
Use ONLY the below case SOP / PDF text to answer.
No external knowledge. No assumptions.

{prefix}CONTEXT:
{context}

Question: {query}

If answer not found, say "Not found in dataset".
Answer in max 2 sentences:
"""

    try:
        ans = OllamaLLM(model=LLM_MODEL).invoke(prompt).strip()
        if not ans or "not found" in ans.lower():
            return pre_answer or "Not found in dataset"
        return ans
    except:
        return pre_answer or "Not found in dataset"


# ============ FLASK ROUTES =============

@app.route("/")
def home(): 
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    q = request.json.get("question","").strip()
    if not q: 
        return jsonify(answer="Ask something")
    return jsonify(answer=ask_rag(q))

@app.route("/health")
def health(): 
    return jsonify(status="OK")


# ============ RUN =======================

if __name__ == "__main__":
    print("🚀 Insurance RAG Bot running → http://127.0.0.1:8000")
    app.run(host="0.0.0.0", port=8000)
