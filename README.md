# RAG Chatbot — Qwen2.5-7B GGUF on Docker Compose

## Architecture

```
Client
  │
  ▼
Nginx :8080  ← rate limiting, reverse proxy
  │
  ▼
rag-api :8000  (FastAPI)
  ├── llama-cpp-python  ← Qwen2.5-7B-Instruct-Q4_K_M.gguf (CPU/GPU)
  ├── sentence-transformers  ← paraphrase-multilingual-MiniLM-L12-v2
  └── ChromaDB (embedded)  ← /data/chroma (persistent volume)
```

**Model**: Qwen2.5-7B-Instruct เป็น LLM ขนาดกลางที่รองรับภาษาไทยได้ดี
**Quantization**: Q4_K_M (4-bit) ใช้ RAM ~5–6 GB และเร็วกว่า full precision ~3x
**Embeddings**: Multilingual MiniLM รองรับภาษาไทย + อังกฤษ

---

## Requirements (Ubuntu)

- Ubuntu 22.04 / 24.04
- Docker ≥ 24.0 + Docker Compose v2
- RAM ≥ 12 GB (แนะนำ 16 GB)
- Storage ≥ 20 GB
- (Optional) NVIDIA GPU + CUDA 12+ สำหรับ GPU inference

---

## Quick Start

### 1. Install Docker (ถ้ายังไม่มี)

```bash
curl -fsSL https://get.docker.com | sudo bash
sudo usermod -aG docker $USER
newgrp docker
```

### 2. Clone / copy project

```bash
git clone <your-repo>   # หรือ copy โฟลเดอร์นี้ไป server
cd rag-qwen
```

### 3. รัน (CPU)

```bash
# ดาวน์โหลด model + build + start ทุก services
docker compose up -d

# ดู logs
docker compose logs -f rag-api
```

> ⚠️ ครั้งแรกจะดาวน์โหลด model ~4.7 GB และ build image ~5–10 นาที

### 4. รัน (GPU — NVIDIA)

```bash
# ติดตั้ง NVIDIA Container Toolkit ก่อน
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# แก้ .env: ใส่ N_GPU_LAYERS=35 แล้ว
sed -i 's/N_GPU_LAYERS=0/N_GPU_LAYERS=35/' .env

# แก้ docker-compose.yml เพิ่ม deploy.resources.reservations.devices:
# (เปิดไฟล์ docker-compose.yml และ uncomment ส่วน GPU)
docker compose up -d
```

---

## API Usage

Base URL: `http://localhost:8080`

### Health Check

```bash
curl http://localhost:8080/health
```

```json
{"status":"ok","model_loaded":true,"total_documents":0}
```

### อัปโหลดเอกสาร

```bash
# PDF
curl -X POST http://localhost:8080/upload \
  -F "file=@document.pdf"

# Text file
curl -X POST http://localhost:8080/upload \
  -F "file=@manual.txt"
```

```json
{"status":"ok","chunks_added":42,"doc_id":"a1b2c3d4e5f6"}
```

### Chat (แบบปกติ)

```bash
curl -X POST http://localhost:8080/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "สรุปข้อมูลจากเอกสารให้หน่อย", "top_k": 5}'
```

```json
{
  "answer": "...",
  "sources": [
    {"content": "...", "filename": "document.pdf", "score": 0.92}
  ],
  "elapsed_ms": 3420.5
}
```

### Chat (Streaming)

```bash
curl -N -X POST http://localhost:8080/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "อธิบายวิธีการใช้งาน"}'
```

### ดูรายการเอกสาร

```bash
curl http://localhost:8080/documents
```

### ลบเอกสาร

```bash
curl -X DELETE http://localhost:8080/documents/{doc_id}
```

### API Docs (Swagger)

```
http://localhost:8080/docs
```

---

## Configuration

แก้ไขใน `.env`:

| Variable | Default | คำอธิบาย |
|---|---|---|
| `N_CTX` | 8192 | Context window (tokens) |
| `N_GPU_LAYERS` | 0 | GPU layers (0=CPU, 35=full GPU) |
| `N_THREADS` | 4 | CPU threads |
| `CHUNK_SIZE` | 512 | ขนาด chunk (chars) |
| `CHUNK_OVERLAP` | 64 | Overlap ระหว่าง chunks |
| `NGINX_PORT` | 8080 | Port ที่ expose |
| `MEMORY_LIMIT` | 12G | RAM limit ของ container |

---

## Commands ที่ใช้บ่อย

```bash
# Start
docker compose up -d

# Stop
docker compose down

# Restart API เท่านั้น
docker compose restart rag-api

# ดู logs แบบ real-time
docker compose logs -f rag-api

# เข้า container
docker compose exec rag-api bash

# ดู resource usage
docker stats

# ลบ volumes (ล้าง database ทั้งหมด)
docker compose down -v
```

---

## ต่อยอดเป็น Chatbot

### ใช้ Python client

```python
import httpx

client = httpx.Client(base_url="http://localhost:8080")

# อัปโหลดเอกสาร
with open("data.pdf", "rb") as f:
    resp = client.post("/upload", files={"file": f})
doc_id = resp.json()["doc_id"]

# ถามคำถาม
resp = client.post("/chat", json={"message": "ข้อมูลสำคัญคืออะไร?"})
print(resp.json()["answer"])
```

### ใช้กับ LINE Bot / Telegram Bot
เรียก `POST /chat` จาก webhook handler แล้ว return `answer` กลับไปหาผู้ใช้

### เพิ่ม model อื่น
แก้ `.env`:
```
MODEL_REPO=Qwen/Qwen2.5-14B-Instruct-GGUF
MODEL_FILE=qwen2.5-14b-instruct-q4_k_m.gguf
MEMORY_LIMIT=20G
```
แล้ว `docker compose up -d` ใหม่

---

## Troubleshooting

**Model ไม่ load** → `docker compose logs model-downloader` เพื่อดูสถานะ download

**RAM ไม่พอ** → ลด `N_CTX=4096` หรือเปลี่ยนเป็น Q3_K_M (เล็กกว่า ~4.2 GB)

**ช้ามาก** → เพิ่ม `N_THREADS` หรือเปิด GPU offload

**Port 8080 ถูกใช้อยู่** → แก้ `NGINX_PORT=9090` ใน `.env`
