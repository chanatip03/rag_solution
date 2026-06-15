# ─────────────────────────────────────────────────────────────────────────────
# Jetson Orin — mount CUDA 12.6 จาก host โดยตรง
# ─────────────────────────────────────────────────────────────────────────────
FROM ubuntu:22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH=/usr/local/cuda/bin:$PATH
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev \
    build-essential cmake git curl ca-certificates \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/bin/python

WORKDIR /build
COPY requirements.txt .

RUN pip3 install --no-cache-dir --upgrade pip setuptools wheel

# Install ทุกอย่างยกเว้น llama-cpp-python ก่อน
RUN pip3 install --no-cache-dir \
    fastapi==0.115.5 \
    uvicorn[standard]==0.32.0 \
    python-multipart==0.0.12 \
    pydantic==2.9.2 \
    chromadb==0.5.20 \
    sentence-transformers==3.3.1 \
    pypdf==5.1.0

# Build llama-cpp-python with CUDA จาก host ที่ mount เข้ามา
# CUDA path จะถูก mount ตอน build ด้วย docker-compose
ENV CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=87"
ENV FORCE_CMAKE=1
ENV CUDACXX=/usr/local/cuda/bin/nvcc

RUN pip3 install --no-cache-dir \
    llama-cpp-python==0.3.2 \
    --no-binary llama-cpp-python

# ─────────────────────────────────────────────────────────────────────────────
# Runtime
# ─────────────────────────────────────────────────────────────────────────────
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH=/usr/local/cuda/bin:$PATH
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs:$LD_LIBRARY_PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip \
    libopenblas0 curl \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/bin/python

# Copy packages จาก builder
COPY --from=builder /usr/local/lib/python3.10/dist-packages \
    /usr/local/lib/python3.10/dist-packages
COPY --from=builder /usr/local/bin /usr/local/bin

WORKDIR /app
COPY . .

RUN mkdir -p /data/chroma /models

RUN useradd -m -u 1000 appuser \
    && chown -R appuser:appuser /app /data /models
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", \
    "--workers", "1", "--log-level", "info"]
