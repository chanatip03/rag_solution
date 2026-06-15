"""
Self-RAG Chatbot API with Qwen2.5-3B (GGUF quantized via llama-cpp-python)
"""

import os
import time
import logging
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from rag_engine import RAGEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

rag_engine: Optional[RAGEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_engine
    logger.info("🚀 Starting RAG engine...")
    rag_engine = RAGEngine()
    await rag_engine.initialize()
    logger.info("✅ RAG engine ready!")
    yield
    logger.info("🛑 Shutting down RAG engine...")
    rag_engine = None


app = FastAPI(
    title="Self-RAG Chatbot API",
    description="Self-RAG with Qwen2.5-3B-Instruct GGUF — โมเดลตัดสินใจเองว่าต้องค้น docs ไหม",
    version="2.0.0",
    lifespan=lifespan,
)


# ── Schemas ──────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    top_k: int = 5
    stream: bool = False


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    elapsed_ms: float
    mode: str        # "rag" | "direct"
    decision: str    # "SEARCH" | "ANSWER"
    reason: str      # เหตุผลที่โมเดลตัดสินใจ


class UploadResponse(BaseModel):
    status: str
    chunks_added: int
    doc_id: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    total_documents: int


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=rag_engine is not None and rag_engine.model_loaded,
        total_documents=rag_engine.get_doc_count() if rag_engine else 0,
    )


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """อัปโหลดเอกสาร (PDF / TXT / MD) เข้า vector store"""
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not ready")

    allowed = {".pdf", ".txt", ".md"}
    ext = os.path.splitext(file.filename or "")[-1].lower()
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    content = await file.read()
    result = await rag_engine.add_document(file.filename or "upload", content, ext)
    return UploadResponse(**result)


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """ส่งคำถาม → Self-RAG ตัดสินใจว่าต้องค้น docs ไหม → ตอบ"""
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not ready")

    t0 = time.perf_counter()
    result = await rag_engine.query(req.message, top_k=req.top_k)
    elapsed = (time.perf_counter() - t0) * 1000
    return ChatResponse(elapsed_ms=round(elapsed, 1), **result)


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Streaming version ของ /chat"""
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not ready")

    async def generator():
        async for chunk in rag_engine.query_stream(req.message, top_k=req.top_k):
            yield chunk

    return StreamingResponse(generator(), media_type="text/event-stream")


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """ลบเอกสารออกจาก vector store"""
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not ready")
    deleted = await rag_engine.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status": "deleted", "doc_id": doc_id}


@app.get("/documents")
async def list_documents():
    """แสดงรายการเอกสารทั้งหมด"""
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not ready")
    return {"documents": rag_engine.list_documents()}
