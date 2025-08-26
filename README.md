# Vector Similarity API (GPU)

A FastAPI service that computes vector similarity (cosine or dot). Uses PyTorch and automatically runs on GPU (CUDA) if available.

## Requirements

- Python 3.10+
- PyTorch installed with CUDA for GPU usage

Install deps:

```bash
pip install -r requirements.txt
# Install torch with the correct CUDA version (example for CUDA 12.1)
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio
```

## Run locally

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl -s http://localhost:8000/health | jq
```

Compute similarity:

```bash
curl -s -X POST http://localhost:8000/similarity \
  -H 'Content-Type: application/json' \
  -d '{
    "vector_a": [1, 2, 3],
    "vector_b": [1, 2, 3],
    "metric": "cosine",
    "normalize": true
  }' | jq
```

Response example:

```json
{
  "similarity": 1.0,
  "metric": "cosine",
  "device": "cuda"
}
```

## Docker (GPU)

Build (override `TORCH_INDEX` as needed):

```bash
docker build -t vector-sim-gpu --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121 .
```

Run with GPU:

```bash
docker run --rm -p 8000:8000 --gpus all vector-sim-gpu
```
