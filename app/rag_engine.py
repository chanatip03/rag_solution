"""
Self-RAG Engine
- Model      : Qwen2.5-3B-Instruct-Q4_K_M.gguf  (~2.2 GB RAM)
- Embeddings : paraphrase-multilingual-MiniLM-L12-v2
- Vector DB  : ChromaDB (persistent)

Self-RAG Flow:
  1. DECIDE  — โมเดลตัดสินใจว่าต้องค้น docs ไหม
  2. RETRIEVE — (ถ้าต้องการ) ดึง chunks จาก ChromaDB
  3. GENERATE — ตอบโดยใช้ docs หรือ knowledge ตัวเอง
  4. GRADE    — ประเมินว่าคำตอบดีพอไหม (optional self-check)
"""

import asyncio
import hashlib
import json
import logging
import os
import re
from typing import AsyncGenerator, Literal

import chromadb
from chromadb.config import Settings
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_PATH   = os.getenv("MODEL_PATH",   "/models/qwen2.5-3b-instruct-q4_k_m.gguf")
EMBED_MODEL  = os.getenv("EMBED_MODEL",  "paraphrase-multilingual-MiniLM-L12-v2")
CHROMA_PATH  = os.getenv("CHROMA_PATH",  "/data/chroma")
N_CTX        = int(os.getenv("N_CTX",        "4096"))   # ลดลงจาก 8192 ประหยัด RAM
N_GPU_LAYERS = int(os.getenv("N_GPU_LAYERS", "0"))
N_THREADS    = int(os.getenv("N_THREADS",    "4"))
CHUNK_SIZE   = int(os.getenv("CHUNK_SIZE",   "400"))
CHUNK_OVERLAP= int(os.getenv("CHUNK_OVERLAP","50"))

# Threshold: cosine similarity ต่ำกว่านี้ = docs ไม่ relevant พอ
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.45"))

# ── Prompts ───────────────────────────────────────────────────────────────────

# Step 1: ให้โมเดลตัดสินใจว่าต้องค้น docs ไหม
DECIDE_PROMPT = """\
คุณคือผู้ช่วย AI ที่ต้องตัดสินใจว่าจะตอบคำถามจากความรู้ตัวเองได้ หรือต้องค้นหาในเอกสารก่อน

กฎ:
- ตอบ "SEARCH" ถ้าคำถามเกี่ยวกับข้อมูลเฉพาะ, ตัวเลข, นโยบาย, ขั้นตอน, หรือข้อมูลที่อาจเปลี่ยนแปลงได้
- ตอบ "ANSWER" ถ้าคำถามเป็นความรู้ทั่วไป, คำนิยาม, หรือสิ่งที่แน่ใจว่ารู้แน่นอน

ตอบด้วย JSON เท่านั้น รูปแบบ: {"decision": "SEARCH", "reason": "..."} หรือ {"decision": "ANSWER", "reason": "..."}
ห้ามเพิ่มข้อความอื่นนอกจาก JSON"""

# Step 3a: ตอบโดยใช้ docs
RAG_SYSTEM = """\
คุณคือผู้ช่วย AI ตอบคำถามจากเอกสารที่ให้มา
- ใช้ข้อมูลจากเอกสารเป็นหลัก อ้างอิงแหล่งที่มาเมื่อเหมาะสม
- ถ้าเอกสารไม่มีข้อมูล ให้บอกตรงๆ ว่า "ไม่พบในเอกสาร"
- ตอบภาษาเดียวกับคำถาม กระชับ ชัดเจน"""

# Step 3b: ตอบจาก knowledge ตัวเอง
DIRECT_SYSTEM = """\
คุณคือผู้ช่วย AI ที่ฉลาดและเป็นประโยชน์
ตอบจากความรู้ของตัวเอง กระชับ ชัดเจน ตรงประเด็น
ตอบภาษาเดียวกับคำถาม"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    sentences = re.split(r"(?<=[.!?。！？\n])\s+", text.strip())
    chunks, current, current_len = [], [], 0
    for sent in sentences:
        slen = len(sent)
        if current_len + slen > size and current:
            chunks.append(" ".join(current))
            while current and current_len > overlap:
                current_len -= len(current.pop(0))
        current.append(sent)
        current_len += slen
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if c.strip()]


def parse_text(content: bytes) -> str:
    return content.decode("utf-8", errors="replace")


def parse_pdf(content: bytes) -> str:
    import io, pypdf
    reader = pypdf.PdfReader(io.BytesIO(content))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def fmt_prompt(system: str, user: str) -> str:
    """Qwen ChatML format"""
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


# ── Engine ────────────────────────────────────────────────────────────────────

class RAGEngine:

    def __init__(self):
        self.model_loaded = False
        self._llm: Llama | None = None
        self._embedder: SentenceTransformer | None = None
        self._chroma: chromadb.Collection | None = None
        self._docs_meta: dict[str, dict] = {}

    async def initialize(self):
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_all)

    def _load_all(self):
        logger.info("📦 Loading embedding model …")
        self._embedder = SentenceTransformer(EMBED_MODEL)

        logger.info("🗄️  Connecting ChromaDB …")
        client = chromadb.PersistentClient(
            path=CHROMA_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
        self._chroma = client.get_or_create_collection(
            name="rag_docs",
            metadata={"hnsw:space": "cosine"},
        )

        logger.info(f"🤖 Loading LLM: {MODEL_PATH} …")
        if not os.path.exists(MODEL_PATH):
            logger.warning("⚠️  Model file not found — chat will fail until downloaded.")
        else:
            self._llm = Llama(
                model_path=MODEL_PATH,
                n_ctx=N_CTX,
                n_gpu_layers=N_GPU_LAYERS,
                n_threads=N_THREADS,
                verbose=False,
            )
        self.model_loaded = True
        logger.info("✅ All ready.")

    # ── Docs management ───────────────────────────────────────────────────────

    async def add_document(self, filename: str, content: bytes, ext: str) -> dict:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._add_doc_sync, filename, content, ext)

    def _add_doc_sync(self, filename: str, content: bytes, ext: str) -> dict:
        text = parse_pdf(content) if ext == ".pdf" else parse_text(content)
        chunks = chunk_text(text)
        doc_id = hashlib.md5(content).hexdigest()[:12]

        ids, docs, embeds, metas = [], [], [], []
        for i, chunk in enumerate(chunks):
            emb = self._embedder.encode(chunk).tolist()  # type: ignore
            ids.append(f"{doc_id}_{i}")
            docs.append(chunk)
            embeds.append(emb)
            metas.append({"doc_id": doc_id, "filename": filename, "chunk_idx": i})

        self._chroma.upsert(ids=ids, documents=docs, embeddings=embeds, metadatas=metas)  # type: ignore
        self._docs_meta[doc_id] = {"filename": filename, "chunks": len(chunks)}
        logger.info(f"✅ '{filename}': {len(chunks)} chunks added (id={doc_id})")
        return {"status": "ok", "chunks_added": len(chunks), "doc_id": doc_id}

    async def delete_document(self, doc_id: str) -> bool:
        if doc_id not in self._docs_meta:
            return False
        results = self._chroma.get(where={"doc_id": doc_id})  # type: ignore
        if results and results["ids"]:
            self._chroma.delete(ids=results["ids"])  # type: ignore
        del self._docs_meta[doc_id]
        return True

    def get_doc_count(self) -> int:
        return len(self._docs_meta)

    def list_documents(self) -> list[dict]:
        return [{"doc_id": k, **v} for k, v in self._docs_meta.items()]

    # ── Self-RAG core ─────────────────────────────────────────────────────────

    def _llm_call(self, prompt: str, max_tokens: int = 128, temperature: float = 0.1) -> str:
        """ยิง LLM แบบ sync แล้ว return text"""
        out = self._llm(  # type: ignore
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
            repeat_penalty=1.1,
            stop=["<|im_end|>", "<|im_start|>"],
        )
        return out["choices"][0]["text"].strip()  # type: ignore

    def _step1_decide(self, question: str) -> tuple[Literal["SEARCH", "ANSWER"], str]:
        """
        Step 1 — DECIDE
        ให้โมเดลตัดสินใจว่าจะตอบเองหรือต้องค้น docs
        return: ("SEARCH"|"ANSWER", reason)
        """
        prompt = fmt_prompt(DECIDE_PROMPT, f"คำถาม: {question}")
        raw = self._llm_call(prompt, max_tokens=80, temperature=0.05)

        # parse JSON — ถ้า parse ไม่ได้ default เป็น SEARCH (ปลอดภัยกว่า)
        try:
            # หา JSON ในข้อความ (โมเดลเล็กบางทีมีขยะมาด้วย)
            match = re.search(r'\{.*?\}', raw, re.DOTALL)
            data = json.loads(match.group()) if match else {}
            decision = data.get("decision", "SEARCH").upper()
            reason   = data.get("reason", "")
            if decision not in ("SEARCH", "ANSWER"):
                decision = "SEARCH"
        except Exception:
            decision, reason = "SEARCH", "parse error — defaulting to SEARCH"

        logger.info(f"[Self-RAG] DECIDE → {decision} | {reason}")
        return decision, reason  # type: ignore

    def _step2_retrieve(self, question: str, top_k: int) -> list[dict]:
        """
        Step 2 — RETRIEVE
        ดึง chunks จาก ChromaDB กรองเฉพาะที่ relevance score สูงพอ
        """
        if self._chroma.count() == 0:  # type: ignore
            return []

        emb = self._embedder.encode(question).tolist()  # type: ignore
        results = self._chroma.query(  # type: ignore
            query_embeddings=[emb],
            n_results=min(top_k, self._chroma.count()),  # type: ignore
            include=["documents", "metadatas", "distances"],
        )
        if not results or not results["ids"][0]:
            return []

        sources = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            score = round(1 - dist, 4)  # cosine similarity
            if score >= RELEVANCE_THRESHOLD:   # กรอง noise ออก
                sources.append({
                    "content":   doc,
                    "filename":  meta.get("filename", "unknown"),
                    "chunk_idx": meta.get("chunk_idx", 0),
                    "score":     score,
                })

        logger.info(f"[Self-RAG] RETRIEVE → {len(sources)} relevant chunks (threshold={RELEVANCE_THRESHOLD})")
        return sources

    def _step3_generate(self, question: str, sources: list[dict], max_tokens: int = 768) -> str:
        """
        Step 3 — GENERATE
        ถ้ามี sources → ใช้ RAG prompt
        ถ้าไม่มี → ตอบจาก knowledge ตัวเอง
        """
        if sources:
            context = "\n\n".join(
                f"[{i+1}] (จาก: {s['filename']}, score={s['score']})\n{s['content']}"
                for i, s in enumerate(sources)
            )
            user_msg = f"เอกสารอ้างอิง:\n{context}\n\nคำถาม: {question}"
            prompt = fmt_prompt(RAG_SYSTEM, user_msg)
        else:
            prompt = fmt_prompt(DIRECT_SYSTEM, question)

        return self._llm_call(prompt, max_tokens=max_tokens, temperature=0.3)

    # ── Public query API ──────────────────────────────────────────────────────

    def _query_sync(self, question: str, top_k: int) -> dict:
        if not self._llm:
            raise RuntimeError("LLM not loaded")

        # Step 1: Decide
        decision, reason = self._step1_decide(question)

        sources: list[dict] = []
        used_docs = False

        if decision == "SEARCH":
            # Step 2: Retrieve
            sources = self._step2_retrieve(question, top_k)
            used_docs = bool(sources)

            if not sources:
                logger.info("[Self-RAG] No relevant docs found → fallback to direct answer")

        # Step 3: Generate
        answer = self._step3_generate(question, sources)

        return {
            "answer":    answer,
            "sources":   sources,
            "mode":      "rag" if used_docs else "direct",
            "decision":  decision,
            "reason":    reason,
        }

    async def query(self, question: str, top_k: int = 5) -> dict:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._query_sync, question, top_k)

    # ── Streaming ─────────────────────────────────────────────────────────────

    async def query_stream(self, question: str, top_k: int = 5) -> AsyncGenerator[str, None]:
        if not self._llm:
            raise RuntimeError("LLM not loaded")

        loop = asyncio.get_event_loop()

        # Steps 1-2 ทำก่อน (ไม่ stream)
        decision, reason = await loop.run_in_executor(
            None, self._step1_decide, question
        )

        sources: list[dict] = []
        if decision == "SEARCH":
            sources = await loop.run_in_executor(
                None, self._step2_retrieve, question, top_k
            )

        # ส่ง metadata ก่อน
        meta = {
            "decision": decision,
            "reason":   reason,
            "mode":     "rag" if sources else "direct",
            "sources":  sources,
        }
        yield f"event: meta\ndata: {json.dumps(meta, ensure_ascii=False)}\n\n"

        # Build prompt
        if sources:
            context = "\n\n".join(
                f"[{i+1}] (จาก: {s['filename']})\n{s['content']}"
                for i, s in enumerate(sources)
            )
            user_msg = f"เอกสารอ้างอิง:\n{context}\n\nคำถาม: {question}"
            prompt = fmt_prompt(RAG_SYSTEM, user_msg)
        else:
            prompt = fmt_prompt(DIRECT_SYSTEM, question)

        # Stream tokens
        stream = self._llm(
            prompt,
            max_tokens=768,
            temperature=0.3,
            top_p=0.9,
            repeat_penalty=1.1,
            stop=["<|im_end|>", "<|im_start|>"],
            stream=True,
        )
        for chunk in stream:  # type: ignore
            token = chunk["choices"][0]["text"]
            if token:
                yield f"data: {token}\n\n"
                await asyncio.sleep(0)

        yield "data: [DONE]\n\n"
