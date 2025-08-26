from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, conlist
from typing import List, Literal, Optional
import torch

app = FastAPI(title="Vector Similarity API", version="1.0.0")


class SimilarityRequest(BaseModel):
    vector_a: List[float]
    vector_b: List[float]
    metric: Optional[Literal["cosine", "dot"]] = "cosine"
    normalize: Optional[bool] = True


class SimilarityResponse(BaseModel):
    similarity: float
    metric: str
    device: str


def _to_device_tensor(vector: List[float], device: torch.device) -> torch.Tensor:
    tensor = torch.tensor(vector, dtype=torch.float32, device=device)
    return tensor


@app.get("/health")
def health() -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return {"status": "ok", "device": device, "cuda_devices": torch.cuda.device_count() if torch.cuda.is_available() else 0}


@app.post("/similarity", response_model=SimilarityResponse)
def compute_similarity(req: SimilarityRequest) -> SimilarityResponse:
    if len(req.vector_a) == 0 or len(req.vector_b) == 0:
        raise HTTPException(status_code=400, detail="Vectors must be non-empty")
    if len(req.vector_a) != len(req.vector_b):
        raise HTTPException(status_code=400, detail="Vectors must have the same length")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a = _to_device_tensor(req.vector_a, device)
    b = _to_device_tensor(req.vector_b, device)

    if req.metric == "dot":
        if req.normalize:
            a_norm = torch.nn.functional.normalize(a, dim=0)
            b_norm = torch.nn.functional.normalize(b, dim=0)
            sim = torch.dot(a_norm, b_norm)
        else:
            sim = torch.dot(a, b)
        similarity_value = float(sim.item())
        return SimilarityResponse(similarity=similarity_value, metric="dot" if not req.normalize else "cosine_normalized_dot", device=str(device))

    # cosine similarity
    a_norm = torch.nn.functional.normalize(a, dim=0)
    b_norm = torch.nn.functional.normalize(b, dim=0)
    sim = torch.dot(a_norm, b_norm)
    similarity_value = float(sim.item())
    return SimilarityResponse(similarity=similarity_value, metric="cosine", device=str(device))