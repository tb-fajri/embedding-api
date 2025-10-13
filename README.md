# 🧠 EmbeddingGemma Local API

FastAPI service untuk menghasilkan **text embeddings** menggunakan model **[Google EmbeddingGemma 300M](https://huggingface.co/google/embeddinggemma-300M)** secara **lokal dan offline**.

---

## 🚀 Fitur

- ✅ Menghasilkan embedding dari teks (misal: diagnosa medis, dokumen, dll)
- ⚙️ Menggunakan model **EmbeddingGemma 300M** yang disimpan lokal
- 🧩 Fallback otomatis ke model open (`sentence-transformers/all-MiniLM-L6-v2`) jika model lokal belum ada
- 🌐 Dibangun dengan **FastAPI** (simple REST API)
- 🔒 Tidak butuh koneksi internet setelah model diunduh

---

## 🧰 Persyaratan

Pastikan environment sudah terpasang:

```bash
Python >= 3.9
pip install fastapi uvicorn sentence-transformers torch huggingface_hub


💡 Disarankan pakai virtual environment:

python3 -m venv .venv
source .venv/bin/activate

📦 Struktur Folder
embedding-api/
├── main.py
├── README.md
└── models/
    └── embeddinggemma-300M/

🧩 1️⃣ Download Model dari Hugging Face
🔹 Step A — Login ke Hugging Face

Buka https://huggingface.co/settings/tokens

Klik New token

Pilih Read access

Salin token misal: hf_xxxxxxxxxxxxxxxxxx

🔹 Step B — Request Access ke Model (WAJIB)

Masuk ke halaman model:
👉 https://huggingface.co/google/embeddinggemma-300M

Lalu klik tombol:

[✔] I have read the license and agree to its terms


Ini wajib supaya akun kamu bisa download modelnya.

🔹 Step C — Download Model (via CLI)
huggingface-cli login --token hf_xxxxxxxxxxxxxxxxxx

huggingface-cli download google/embeddinggemma-300M \
  --local-dir ./models/embeddinggemma-300M \
  --token hf_xxxxxxxxxxxxxxxxxx

huggingface-cli download google/gemma-3-270m-it \
  --local-dir ./models/gemma-3-270m-it



Atau lewat Python script:

from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="google/embeddinggemma-300M",
    local_dir="./models/embeddinggemma-300M",
    token="hf_xxxxxxxxxxxxxxxxxx"
)

⚙️ 2️⃣ Jalankan API Lokal
uvicorn main:app --host 0.0.0.0 --port 8000 --reload


Buka dokumentasi interaktif:
👉 http://127.0.0.1:8000/docs

🧪 3️⃣ Contoh Request
curl -X POST http://127.0.0.1:8000/embed \
  -H "Content-Type: application/json" \
  -d '{"diagnosa_kerja": "pasien sakit kepala 2 hari"}'


Hasil:

{
  "text": "pasien sakit kepala 2 hari",
  "embedding": [0.0123, -0.0456, 0.0332, ...],
  "dim": 768,
  "model": "./models/embeddinggemma-300M"
}

🧠 Catatan

Model EmbeddingGemma 300M hanya bisa diakses setelah kamu acknowledge license di halaman Hugging Face.

Model hanya perlu diunduh sekali saja, setelah itu API bisa dijalankan sepenuhnya offline.

Jangan commit folder models/ ke git. Tambahkan ke .gitignore:

echo "models/" >> .gitignore

🧩 Fallback Mode

Kalau model lokal belum tersedia, service otomatis akan pakai model:

sentence-transformers/all-MiniLM-L6-v2


(jadi tetap bisa jalan walaupun belum sempat download EmbeddingGemma)

🧱 API Endpoints
Method	Endpoint	Deskripsi
GET	/	Cek status service
POST	/embed	Hasilkan embedding dari teks input
✨ Contoh Output
{
  "text": "diagnosa: demam dan batuk selama 3 hari",
  "embedding": [0.0132, -0.0065, 0.0772, ...],
  "dim": 768,
  "model": "./models/embeddinggemma-300M"
}