from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import torch
import os

# ======================================
# 🔧 KONFIGURASI
# ======================================
LOCAL_MODEL_PATH = "/var/www/embedding-api/models/embeddinggemma-300M"
FALLBACK_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ======================================
# 🧠 LOAD MODEL
# ======================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Loading local model from: {LOCAL_MODEL_PATH}")

try:
    model = SentenceTransformer(LOCAL_MODEL_PATH, device=device)
    print("✅ Local EmbeddingGemma loaded successfully!")
except Exception as e:
    print(f"⚠️ Gagal load model lokal: {e}")
    print(f"🔁 Fallback ke model publik: {FALLBACK_MODEL}")
    model = SentenceTransformer(FALLBACK_MODEL, device=device)

# ======================================
# ⚡ FASTAPI APP
# ======================================
app = FastAPI(
    title="EmbeddingGemma Local API",
    description="API untuk menghasilkan embedding dari model EmbeddingGemma lokal",
    version="1.0.0",
)

# ======================================
# 📥 REQUEST & RESPONSE
# ======================================
class DiagnosaRequest(BaseModel):
    diagnosa_kerja: str

class EmbeddingResponse(BaseModel):
    text: str
    embedding: list[float]
    dim: int
    model: str

# ======================================
# 🌐 ROUTES
# ======================================
@app.get("/")
def root():
    return {"message": "EmbeddingGemma Local API aktif 🔥"}

@app.post("/embed", response_model=EmbeddingResponse)
def embed_text(req: DiagnosaRequest):
    text = req.diagnosa_kerja.strip()
    if not text:
        return {"error": "diagnosa_kerja tidak boleh kosong"}

    with torch.no_grad():
        embedding = model.encode([text], normalize_embeddings=True)[0].tolist()

    return {
        "text": text,
        "embedding": embedding,
        "dim": len(embedding),
        "model": LOCAL_MODEL_PATH,
    }
