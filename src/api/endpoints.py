import os
import time
import yaml
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, model_validator

from src.services.similarity import SimilarityService
from src.services.ab_testing import ABTestController


# ---------- Request/Response models ----------
class FindSimilarRequest(BaseModel):
    # Provide exactly one:
    app_id: Optional[str] = None
    embedding: Optional[List[float]] = None

    k: int = 10
    version: Optional[str] = None  # "v1" | "v2" | None (A/B will choose if None)

    @model_validator(mode='after')
    def one_of_id_or_embedding(self):
        a, e = self.app_id, self.embedding
        if (a is None) == (e is None):
            raise ValueError("Provide exactly one of: app_id OR embedding")
        if self.k <= 0:
            raise ValueError("k must be > 0")
        if self.version is not None and self.version not in ("v1", "v2"):
            raise ValueError("version must be 'v1' or 'v2' if provided")
        return self


class FindSimilarResponse(BaseModel):
    version: str
    hits: List[dict]
    info: str


# ---------- App wiring ----------
app = FastAPI(title="MobUpps ML Service", version="1.0.0")

# Add root endpoint
@app.get("/")
def root():
    return {
        "message": "MobUpps ML Service is running",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": ["/health", "/metrics", "/find-similar"]
    }

CONFIG_PATH = os.getenv("CONFIG_PATH", "src/config/config.yaml")
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

DATA_ROOT = os.getenv("DATA_ROOT", CFG["paths"]["data_root"])

SIM = SimilarityService(
    data_root=DATA_ROOT,
    path_v1=CFG["similarity"]["path_v1"],
    path_v2=CFG["similarity"]["path_v2"],
)

AB = ABTestController(split_v1=int(CFG.get("ab_split_v1", 50)))


# ---------- Endpoints ----------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/find-similar", response_model=FindSimilarResponse)
def find_similar(req: FindSimilarRequest):
    # Which version to use?
    version = req.version or AB.choose()

    t0 = time.time()
    try:
        if req.embedding is not None:
            hits = SIM.find_by_embedding(req.embedding, req.k, version)
            info = "embedding-query"
        else:
            hits = SIM.find_by_app_id(req.app_id, req.k, version)
            info = "app-id-query" if hits else f"app_id '{req.app_id}' not found"
    except ValueError as e:
        # invalid input (bad shape, k<=0, etc.)
        raise HTTPException(status_code=422, detail=str(e))
    except FileNotFoundError as e:
        # model files missing
        raise HTTPException(status_code=503, detail=f"Model assets missing: {e}")
    except Exception:
        raise HTTPException(status_code=500, detail="Internal error")

    took_ms = (time.time() - t0) * 1000.0
    outcome = float(hits[0]["score"]) if hits else 0.0
    AB.record(version, took_ms, outcome)

    return {"version": version, "hits": hits, "info": info}


@app.get("/metrics")
def metrics():
    return {
        "sim": SIM.metrics,                       # { total_queries, avg_latency_ms }
        "ab": {
            "split_v1": AB.split_v1,
            "v1": AB.stats["v1"],
            "v2": AB.stats["v2"],
            "winner": AB.winner(),
        },
    }