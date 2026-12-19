"""
RAG AI Teaching Assistant - web backend (FastAPI)

Put this file and the `static/` folder in the SAME folder as your
`embeddings.joblib` (the file created by preprocess_json.py), then run:

    python app.py

and open http://127.0.0.1:8000

Your existing scripts are not modified. This backend repeats the same logic as
process_incoming.py (bge-m3 embeddings + cosine similarity + llama3.2 prompt),
but as an API instead of a terminal prompt.
"""
import os
import threading
import time
import webbrowser
from pathlib import Path

import joblib
import numpy as np
import requests
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------------------------
# Settings (same values as in your scripts; override with environment vars)
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
EMBEDDINGS_FILE = os.getenv("EMBEDDINGS_FILE", "embeddings.joblib")
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

REQUIRED_COLUMNS = ["title", "number", "start", "end", "text", "embedding"]

# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
DF = None
MATRIX = None
LOAD_ERROR = None
_load_lock = threading.Lock()


def _find_embeddings_file():
    candidates = [BASE_DIR / EMBEDDINGS_FILE, Path.cwd() / EMBEDDINGS_FILE]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_data(force=False):
    """Load embeddings.joblib into memory. Returns True when data is ready."""
    global DF, MATRIX, LOAD_ERROR
    with _load_lock:
        if DF is not None and not force:
            return True

        path = _find_embeddings_file()
        if path is None:
            LOAD_ERROR = (
                f"'{EMBEDDINGS_FILE}' was not found. Put app.py in the same folder "
                "as embeddings.joblib (created by preprocess_json.py)."
            )
            DF, MATRIX = None, None
            return False

        try:
            df = joblib.load(path)
            missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
            if missing:
                raise ValueError(f"missing columns: {', '.join(missing)}")
            df = df.reset_index(drop=True)
            matrix = np.vstack(df["embedding"].values)
        except Exception as exc:  # noqa: BLE001
            LOAD_ERROR = f"Could not read {path.name}: {exc}"
            DF, MATRIX = None, None
            return False

        DF, MATRIX, LOAD_ERROR = df, matrix, None
        return True


# --------------------------------------------------------------------------
# Ollama helpers (same calls as process_incoming.py)
# --------------------------------------------------------------------------
def _ollama_post(endpoint, payload, timeout):
    try:
        r = requests.post(f"{OLLAMA_URL}{endpoint}", json=payload, timeout=timeout)
    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Cannot reach Ollama. Start it (run 'ollama serve' or open the Ollama app) and try again.",
        )
    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="Ollama took too long to respond. Try again.")

    try:
        data = r.json()
    except ValueError:
        raise HTTPException(status_code=502, detail="Ollama returned an unreadable response.")

    if r.status_code != 200 or "error" in data:
        message = data.get("error", f"HTTP {r.status_code}")
        raise HTTPException(status_code=502, detail=f"Ollama error: {message}")
    return data


def create_embedding(text_list):
    data = _ollama_post("/api/embed", {"model": EMBED_MODEL, "input": text_list}, timeout=120)
    return data["embeddings"]


def inference(prompt):
    return _ollama_post(
        "/api/generate",
        {"model": LLM_MODEL, "prompt": prompt, "stream": False},
        timeout=900,
    )


def build_prompt(question, chunks_json):
    # Same prompt as process_incoming.py
    return f'''I am teaching web development in my Sigma web development course. Here are video subtitle chunks contaning video title,video number, start time in second, end time in seconds, the text at that time:

{chunks_json}
--------------------------------------------------
"{question}"
User asked this question related to the video chunks, you have to answer in a human way (dont mention the above format it just for you) where and how much content is taught in which video (in which video and and what timestamp) and guide the user to go to that particular video. If user asks unrelated question, tell him you can only answers related to the course
'''


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
app = FastAPI(title="RAG AI Teaching Assistant")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=10)


@app.on_event("startup")
def _startup():
    load_data()


@app.get("/api/status")
def status():
    data_ready = load_data()
    info = {
        "data_loaded": data_ready,
        "data_error": None if data_ready else LOAD_ERROR,
        "chunks": int(len(DF)) if data_ready else 0,
        "videos": int(DF["number"].nunique()) if data_ready else 0,
        "ollama_running": False,
        "embed_model": EMBED_MODEL,
        "llm_model": LLM_MODEL,
        "embed_model_ready": False,
        "llm_model_ready": False,
    }
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        names = [m.get("name", "") for m in r.json().get("models", [])]
        info["ollama_running"] = True
        info["embed_model_ready"] = any(n.split(":")[0] == EMBED_MODEL.split(":")[0] for n in names)
        info["llm_model_ready"] = any(n.split(":")[0] == LLM_MODEL.split(":")[0] for n in names)
    except Exception:  # noqa: BLE001
        pass
    return info


@app.post("/api/ask")
def ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please type a question.")

    if not load_data():
        raise HTTPException(status_code=503, detail=LOAD_ERROR)

    started = time.time()

    # 1) Embed the question
    question_embedding = create_embedding([question])[0]

    # 2) Cosine similarity against every stored chunk
    similarities = cosine_similarity(MATRIX, [question_embedding]).flatten()
    top_idx = similarities.argsort()[::-1][: req.top_k]
    top_df = DF.iloc[top_idx]

    # 3) Build the prompt and ask the LLM
    chunks_json = top_df[["title", "number", "start", "end", "text"]].to_json(orient="records")
    prompt = build_prompt(question, chunks_json)
    result = inference(prompt)
    answer = (result.get("response") or "").strip() or "The model returned an empty answer. Try rephrasing your question."

    sources = []
    for idx in top_idx:
        row = DF.iloc[idx]
        sources.append(
            {
                "number": str(row["number"]),
                "title": str(row["title"]),
                "start": float(row["start"]),
                "end": float(row["end"]),
                "text": str(row["text"]).strip(),
                "score": round(float(similarities[idx]), 4),
            }
        )

    return {
        "answer": answer,
        "sources": sources,
        "seconds": round(time.time() - started, 1),
    }


@app.post("/api/reload")
def reload_data():
    ok = load_data(force=True)
    if not ok:
        raise HTTPException(status_code=503, detail=LOAD_ERROR)
    return {"chunks": int(len(DF)), "videos": int(DF["number"].nunique())}


# --------------------------------------------------------------------------
# Frontend
# --------------------------------------------------------------------------
@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    url = f"http://{HOST}:{PORT}"
    print(f"\n  RAG AI Teaching Assistant running at {url}\n  Press Ctrl+C to stop.\n")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=HOST, port=PORT)
