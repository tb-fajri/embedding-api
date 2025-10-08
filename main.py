from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from huggingface_hub import HfApi
import torch
import os
from dotenv import load_dotenv

load_dotenv() # Muat environment variables dari file .env

# ========== KONFIGURASI ==========
HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_ID = "google/embeddinggemma-300M"
# Variabel FALLBACK_MODEL sudah dihapus karena tidak diperlukan lagi

# ========== CEK TOKEN HF ==========
if not HF_TOKEN:
    raise RuntimeError("❌ HF_TOKEN tidak ditemukan. Pastikan ada di file .env atau environment Anda.")

# ========== CEK LOGIN HF HUB ==========
api = HfApi()
try:
    who = api.whoami(token=HF_TOKEN)
    print(f"🔑 Logged in as: {who['name']}")
except Exception as e:
    # Jika login gagal, program langsung berhenti
    raise RuntimeError(f" Gagal autentikasi Hugging Face. Cek kembali token Anda. Error: {e}")

# ========== INISIALISASI MODEL (TANPA FALLBACK) ==========
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"🚀 Memuat model {MODEL_ID} di {device}...")
try:
    # Hanya mencoba memuat model Gemma
    model = SentenceTransformer(MODEL_ID, device=device, use_auth_token=HF_TOKEN)
    print("✅ Model Gemma berhasil dimuat!")
except Exception as e:
    # Jika gagal, cetak error detail dan hentikan program
    print(f" FATAL: Gagal memuat model '{MODEL_ID}'. Aplikasi akan berhenti.")
    print(f" Error: {e}")
    print(" Pastikan HF_TOKEN sudah benar dan Anda memiliki akses ke model di Hugging Face.")
    raise RuntimeError(f"Tidak bisa memuat model esensial: {MODEL_ID}") from e


# ========== FASTAPI APP ==========
app = FastAPI(
    title="Gemma Embedding API",
    description="API untuk menghasilkan embedding dari teks menggunakan EmbeddingGemma (tanpa fallback)",
    version="1.2.0" # Versi dinaikkan
)

# ========== REQUEST SCHEMA ==========
class DiagnosaRequest(BaseModel):
    diagnosa_kerja: str

# ========== RESPONSE SCHEMA ==========
class EmbeddingResponse(BaseModel):
    text: str
    embedding: list[float]
    dim: int
    model: str

# ========== ROUTES ==========
@app.get("/")
def root():
    return {"message": "Gemma Embedding API aktif 🔥"}

@app.post("/embed", response_model=EmbeddingResponse)
def embed_text(req: DiagnosaRequest):
    text = req.diagnosa_kerja.strip()

    if not text:
        return {"error": "diagnosa_kerja tidak boleh kosong"}

    # Generate embedding
    with torch.no_grad():
        embedding = model.encode([text], normalize_embeddings=True)[0].tolist()

    return {
        "text": text,
        "embedding": embedding,
        "dim": len(embedding),
        "model": MODEL_ID # Langsung pakai MODEL_ID karena pasti Gemma
    }