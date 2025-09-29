# Animal NLP Project – Auto Categorization & Tag Suggestion
End‑to‑end NLP text classification for konten komunitas pecinta hewan (Bahasa Indonesia).

## Tasks
1. Single‑label Category: `Adopsi`, `Rescue`, `Hilang/Found`, `Edukasi`, `Hiburan`
2. Multi‑label Tag Suggestion: semicolon‑separated tag candidates ranked (top‑k)

## Key Features
- Config‑driven pipeline (`configs/default.yaml`)
- TF‑IDF bi‑gram vectorization + Logistic Regression (multi‑label via OneVsRest)
- Training, evaluation, prediction CLI scripts
- FastAPI service endpoint `/predict` (optional scores)
- Persisted `MultiLabelBinarizer` for stable tag space
- Metrics JSON export (`models/metrics/metrics.json`)

## Quickstart (Windows PowerShell)
```powershell
python -m venv .venv
./.venv/Scripts/Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

# Train
python -m src.animal_nlp.train --config configs/default.yaml

# Evaluate
python -m src.animal_nlp.eval --config configs/default.yaml

# Predict (CLI)
python -m src.animal_nlp.predict --text "Ketemu anak kucing di Dago, butuh adopter cepat" --top_k 5

# Serve API
uvicorn src.animal_nlp.service:app --reload --port 8000
```

Test service:
```powershell
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"caption":"Butuh adopter untuk anak kucing lucu Bandung","top_k":5,"return_scores":true}'
```

Example response:
```json
{
	"category": "Adopsi",
	"tags": ["Kucing", "Kitten", "Bandung", "Rescue", "Steril"],
	"scores": {"Kucing": 6.12, "Kitten": 5.44, "Bandung": 4.01, "Rescue": 3.22, "Steril": 2.98}
}
```
(Scores are illustrative.)

### Generate Consolidated Report
Setelah training + evaluasi:
```powershell
python -m src.animal_nlp.report --models_dir models
```
Output akan ditulis ke `models/metrics/report.md` berisi ringkasan singkat (jumlah data, akurasi kategori, macro F1 tag, dll).

### Validation & Quality Checks
- **Hold-out split** – `train.py` dan `eval.py` menggunakan seed tetap (42) dengan stratifikasi kategori; hasilnya dicatat ke `models/metrics/metrics.json` dan `models/metrics/report.md`.
- **Cross-validation** – `train.py` menjalankan `StratifiedKFold (n=5)` sebelum training akhir dan menulis ringkasan ke `models/metrics/validation.json` (rata-rata akurasi kategori & macro-F1 tag per fold).
- **Split diagnostics** – training menyimpan `models/splits/train.csv` & `models/splits/test.csv` berisi caption + tag yang sudah dinormalisasi, sehingga mudah untuk manual spot-check.
- **Automated tests** – `pytest` mencakup `tests/test_smoke.py` (retrain & infer), `tests/test_adaptive_tags.py` (strategi tag adaptif), dan `tests/test_report.py` (konsistensi laporan).
- **Manual sanity check** – gunakan CLI/API untuk sampling respons prediksi (lihat contoh `curl` di atas) dan catat temuan.

| Caption (ringkas) | Expected Category | Predicted Category | Expected Tags (raw) | Predicted Tags (top-5) | Catatan |
|-------------------|-------------------|--------------------|---------------------|-------------------------|---------|
| Butuh adopter anak kucing lucu | Adopsi | Adopsi | kucing; kitten | kucing, rescue, anjing, lucu, kesehatan | ✅ kategori sesuai; tag utama `kucing` terdeteksi |
| Biaya operasi kucing patah kaki | Rescue | Rescue | kucing; donasi; emergency | kucing, rescue, kesehatan, anjing, lucu | ✅ kategori sesuai; tag `rescue` terpilih |
| Laporan kehilangan anjing corgi | Hilang/Found | Hilang/Found | anjing; hilang; corgi | anjing, hilang, kucing, kesehatan, rescue | ✅ kategori sesuai; tag `anjing` & `hilang` terambil |
| Tips perawatan kitten | Edukasi | Edukasi | kucing; kitten; vaksin; tips | kucing, kesehatan, tips, anjing, rescue | ✅ kategori sesuai; tag edukasi inti (`kucing`, `tips`) masuk |
| Meme kucing pakai kacamata | Hiburan | Hiburan | kucing; meme; lucu | kucing, lucu, meme, anjing, kesehatan | ✅ kategori sesuai; dua tag hiburan cocok |

> **Rencana peningkatan**: tambahkan K-Fold / StratifiedKFold scoring selama training, serta dokumentasikan checklist manual (mis. 10 sampel uji) di README atau report agar tahap validasi makin kuat.

### Adaptive Tag Selection
Mode default memilih `top_k` tag skor tertinggi. Ubah ke strategi adaptif di `configs/default.yaml`:
```yaml
prediction:
	strategy: min_score_then_top_k
	min_score: 0.2   # misal hanya ambil tag dengan skor >= 0.2, kalau kosong fallback 1 teratas
	top_k_tags: 5
```
CLI & API otomatis mengikuti strategi ini.

### Tag Processing / Normalisasi
Bagian `tag_processing`:
```yaml
tag_processing:
	normalize_case: true
	mapping:
		lucukeren: lucu
		lucu: lucu
		butuhrumah: adopsi
		donasi: rescue
		video: lucu
```
Semua tag akan diturunkan ke huruf kecil (jika `normalize_case: true`), lalu dipetakan sesuai `mapping` sebelum training & filtering frekuensi.

## Project Layout
```
├── configs/
│   └── default.yaml
├── data/
│   └── sample_dataset.csv
├── models/                      # saved artifacts appear here after training
├── notebooks/                   # EDA / experiments
├── src/animal_nlp/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   ├── train.py
│   ├── eval.py
│   ├── predict.py
│   └── service.py
├── tests/
│   └── test_smoke.py
└── requirements.txt
```

## Configuration Reference
`configs/default.yaml` sections:

| Section | Purpose |
|---------|---------|
| random_seed | Reproducibility seed |
| paths | Data + artifact locations |
| training.category_model / tag_model | Model type + hyperparams (LogReg) |
| training.tag_min_freq | Minimum kemunculan tag agar dipakai (filter tag langka) |
| text.vectorizer.params | TF‑IDF parameters (ngram_range, max_df, etc.) |
| prediction | Inference behavior (top_k, use probabilities) |
| service | Host/port metadata (not mandatory) |

## Data Format
CSV columns:
```
caption,category,tags
"Butuh adopter untuk anak kucing lucu",Adopsi,"Kucing;Kitten;Bandung"
```
Add more rows, keep categories in the defined label set. Retrain afterwards.

## Extending
- Add MLflow tracking
- Swap TF‑IDF for IndoBERT embeddings (e.g., sentence-transformers) + classifier
- Hyperparameter search (GridSearchCV or optuna)
- Tag probability calibration (Platt / isotonic)
- Dockerfile + CI workflow

## Notes
- Baseline only; quality improves with more balanced labeled data.
- Ensure consistent tag naming (case-insensitive recommended).

## License
Educational / internal use. Add an explicit license if publishing.
