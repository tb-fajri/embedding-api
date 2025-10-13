from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from vllm import LLM, SamplingParams
import torch
import os

# ======================================
# 🔧 KONFIGURASI
# ======================================
LOCAL_EMBED_PATH  = "/var/www/embedding-api/models/embeddinggemma-300M"
LOCAL_AGENT_PATH  = "/var/www/embedding-api/models/gemma-3-270m-it"
FALLBACK_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ======================================
# 🧠 LOAD MODEL EMBEDDING
# ======================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Loading local embedding model from: {LOCAL_EMBED_PATH }")

try:
    embed_model = SentenceTransformer(LOCAL_EMBED_PATH , device=device)
    print("✅ Local EmbeddingGemma loaded successfully!")
except Exception as e:
    print(f"⚠️ Gagal load model lokal: {e}")
    print(f"🔁 Fallback ke model publik: {FALLBACK_MODEL}")
    embed_model = SentenceTransformer(FALLBACK_MODEL, device=device)

# ======================================
# 🧠 LOAD MODEL vLLM (AGENT)
# ======================================
print(f"🚀 Loading vLLM model: {LOCAL_AGENT_PATH }")
llm = LLM(model=LOCAL_AGENT_PATH )
sampling_params = SamplingParams(temperature=0.7, max_tokens=512)
print("✅ vLLM (Gemma-2B-it) loaded successfully!")

# ======================================
# ⚡ FASTAPI APP
# ======================================
app = FastAPI(
    title="Gemma Local API (Embedding + Agent)",
    description="API untuk menghasilkan embedding & respons AI lokal via Gemma 2B-it",
    version="2.0.0",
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

class AgentRequest(BaseModel):
    prompt: str

class AgentResponse(BaseModel):
    prompt: str
    response: str
    model: str

# ======================================
# 🌐 ROUTES
# ======================================
@app.get("/")
def root():
    return {"message": "🔥 Gemma Local API aktif — embedding & vLLM siap"}

# --------------------------------------
# 🔹 ENDPOINT 1: Embedding
# --------------------------------------
@app.post("/embed", response_model=EmbeddingResponse)
def embed_text(req: DiagnosaRequest):
    text = req.diagnosa_kerja.strip()
    if not text:
        return {"error": "diagnosa_kerja tidak boleh kosong"}

    with torch.no_grad():
        embedding = embed_model.encode([text], normalize_embeddings=True)[0].tolist()

    return {
        "text": text,
        "embedding": embedding,
        "dim": len(embedding),
        "model": LOCAL_EMBED_PATH ,
    }

# --------------------------------------
# 🔹 ENDPOINT 2: vLLM Agent (Gemma 2B)
# --------------------------------------
@app.post("/agent/respond", response_model=AgentResponse)
def agent_respond(req: AgentRequest):
    prompt = req.prompt.strip()
    if not prompt:
        return {"error": "prompt tidak boleh kosong"}

    outputs = llm.generate([prompt], sampling_params)
    response_text = outputs[0].outputs[0].text

    return {
        "prompt": prompt,
        "response": response_text.strip(),
        "model": LOCAL_AGENT_PATH ,
    }
