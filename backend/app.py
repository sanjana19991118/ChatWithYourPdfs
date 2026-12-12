from io import BytesIO
import os
from pathlib import Path
import time  # [CHANGE 1]

from dotenv import load_dotenv
import faiss
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from google import genai
from google.genai.errors import ClientError  # [CHANGE 1]
import numpy as np
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_FILE = BASE_DIR / "frontend" / "index.html"

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-4-hydrogen"

app = FastAPI(title="Chat With Your PDFs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

docs_by_file: dict[str, list[dict]] = {}
store = {"index": None, "chunks": []}


class QuestionRequest(BaseModel):
    question: str


# [CHANGE 2] Added friendly_gemini_error to map 429 / daily quota / API errors to user-friendly messages
def friendly_gemini_error(exc: ClientError, action: str) -> HTTPException:
    raw = str(exc)
    is_rate_limit = exc.code == 429 or "RESOURCE_EXHAUSTED" in raw
    is_daily = "PerDay" in raw or "per day" in raw.lower()

    if is_rate_limit and is_daily:
        return HTTPException(
            status_code=429,
            detail=(
                "Daily AI quota reached for this demo. "
                "Please try again later once the daily limit resets."
            ),
        )
    if is_rate_limit:
        return HTTPException(
            status_code=429,
            detail=(
                "Too many requests right now. "
                "Please wait about 30 seconds and try again."
            ),
        )
    return HTTPException(
        status_code=502,
        detail=f"Unable to {action} right now. Please try again shortly.",
    )


def chunk_text(text: str, size: int = 500, overlap: int = 75) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    step = max(1, size - overlap)
    while start < len(cleaned):
        piece = cleaned[start : start + size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks


def embed_texts(texts: list[str]) -> np.ndarray:
    if client is None:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not set. Add it to Render Environment Variables.",
        )
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    batch_size = 50
    all_vecs: list[list[float]] = []

    # [CHANGE 3] Added burst-rate retry (skipping retries on daily quota) and friendly error handling
    max_retries = 2
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        attempt = 0

        while True:
            try:
                result = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=batch,
                )
                for emb in result.embeddings:
                    all_vecs.append(emb.values)
                break
            except ClientError as exc:
                raw = str(exc)
                is_rate_limit = exc.code == 429 or "RESOURCE_EXHAUSTED" in raw
                is_daily = "PerDay" in raw or "per day" in raw.lower()
                if is_rate_limit and not is_daily and attempt < max_retries:
                    attempt += 1
                    time.sleep(min(20, 5 * (2 ** (attempt - 1))))
                    continue
                raise friendly_gemini_error(exc, "process PDF embeddings") from exc

    vecs = np.array(all_vecs, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vecs / norms


def rebuild_index() -> None:
    all_chunks = [item for items in docs_by_file.values() for item in items]
    store["chunks"] = all_chunks

    if not all_chunks:
        store["index"] = None
        return

    texts = [c["text"] for c in all_chunks]
    vecs = embed_texts(texts)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    store["index"] = index


def generate_answer(question: str, context_chunks: list[dict]) -> str:
    if client is None:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not set. Add it to Render Environment Variables.",
        )

    context = "\n\n".join(
        f"[{c['source']} - Page {c['page']}] {c['text']}" for c in context_chunks
    )
    prompt = f"""Answer the user's question using ONLY the PDF excerpts below.
Cite the file name and page number like [notes.pdf, Page 2]. If the answer is not in the excerpts, say you could not find it in the uploaded notes.

Excerpts:
{context}

Question: {question}"""

    # [CHANGE 4] Wrapped generate_content in try/except ClientError to return friendly JSON errors
    try:
        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
        )
    except ClientError as exc:
        raise friendly_gemini_error(exc, "generate an answer") from exc

    return response.text or "No response generated."


@app.get("/")
async def serve_ui():
    if not FRONTEND_FILE.exists():
        return {"status": "ok", "message": "API running. Frontend is hosted separately."}
    return FileResponse(FRONTEND_FILE)


@app.post("/upload")
async def upload_pdfs(files: list[UploadFile] = File(...)):
    total_pages = 0
    added_files: list[str] = []

    for file in files:
        filename = file.filename or "uploaded.pdf"
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"'{filename}' is not a PDF.")

        raw_bytes = await file.read()
        try:
            reader = PdfReader(BytesIO(raw_bytes))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read '{filename}': {exc}")

        total_pages += len(reader.pages)

        file_records: list[dict] = []
        for page_idx, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for piece in chunk_text(page_text, size=500, overlap=75):
                file_records.append({
                    "text": piece,
                    "page": page_idx,
                    "source": filename,
                })

        if not file_records:
            raise HTTPException(
                status_code=400,
                detail=f"No extractable text found in '{filename}'.",
            )

        docs_by_file[filename] = file_records
        added_files.append(filename)

    rebuild_index()

    return {
        "files": list(docs_by_file.keys()),
        "added_files": added_files,
        "pages_in_batch": total_pages,
        "total_chunks": len(store["chunks"]),
    }


@app.post("/ask")
async def ask_question(payload: QuestionRequest):
    if store["index"] is None or not store["chunks"]:
        raise HTTPException(status_code=400, detail="Upload at least one PDF first.")

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    q = embed_texts([question])
    k = min(3, len(store["chunks"]))
    _, ids = store["index"].search(q, k)

    matched: list[dict] = []
    sources: list[str] = []
    for idx in ids[0]:
        if 0 <= idx < len(store["chunks"]):
            item = store["chunks"][idx]
            matched.append(item)
            label = f"{item['source']} (Page {item['page']})"
            if label not in sources:
                sources.append(label)

    answer = generate_answer(question, matched)
    return {"answer": answer, "sources": sources}


@app.post("/reset")
async def reset_session():
    docs_by_file.clear()
    store["index"] = None
    store["chunks"] = []
    return {"status": "cleared"}