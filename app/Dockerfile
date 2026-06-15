# ─────────────────────────────────────────────────────────────────────────────
# Jetson Orin — JetPack 6.x (R36) + CUDA 12.6
# ใช้ l4t-cuda base image เพื่อให้ llama.cpp เข้าถึง GPU ได้
# ─────────────────────────────────────────────────────────────────────────────
FROM nvcr.io/nvidia/l4t-cuda:12.6.11-devel AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev \
    build-essential cmake git curl ca-certificates \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

# ให้ python3 เป็น default
RUN ln -sf /usr/bin/python3 /usr/bin/python

WORKDIR /build
COPY requirements.txt .

# Build llama-cpp-python with CUDA สำหรับ Jetson (aarch64 + nvgpu)
ENV CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=87"
ENV FORCE_CMAKE=1
ENV CUDACXX=/usr/local/cuda/bin/nvcc

RUN pip3 install --no-cache-dir --upgrade pip setuptools wheel \
 && pip3 install --no-cache-dir \
    fastapi==0.115.5 \
    uvicorn[standard]==0.32.0 \
    python-multipart==0.0.12 \
    pydantic==2.9.2 \
    chromadb==0.5.20 \
    sentence-transformers==3.3.1 \
    pypdf==5.1.0 \
 && pip3 install --no-cache-dir \
    llama-cpp-python==0.3.2 \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu126

# ─────────────────────────────────────────────────────────────────────────────
# Runtime image (ใช้ base เดียวกัน เพื่อให้ CUDA libs ครบ)
# ─────────────────────────────────────────────────────────────────────────────
FROM nvcr.io/nvidia/l4t-cuda:12.6.11-runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip \
    libopenblas0 curl \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/bin/python

# Copy packages จาก builder
COPY --from=builder /usr/local/lib/python3/dist-packages \
                    /usr/local/lib/python3/dist-packages
COPY --from=builder /usr/local/bin /usr/local/bin

WORKDIR /app
COPY . .

RUN mkdir -p /data/chroma /models

RUN useradd -m -u 1000 appuser \
 && chown -R appuser:appuser /app /data /models
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--log-level", "info"]
