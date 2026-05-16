# 💱 USD/IDR Predictor

> Analisis Komparatif 5 Algoritma Machine Learning untuk Prediksi Nilai Tukar Rupiah (IDR) terhadap Dolar Amerika (USD)  
> **Proyek UTS — Praktikum Kecerdasan Buatan**

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-2.3-lightgrey.svg)](https://flask.palletsprojects.com)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange.svg)](https://tensorflow.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 🌐 Demo

**[https://usdidr-predictor.my.id](https://usdidr-predictor.my.id)**

---

## 📊 Algoritma yang Digunakan

| No | Algoritma | Tipe | Keterangan |
|----|-----------|------|------------|
| 1 | **Linear Regression** | Supervised | Baseline statistik klasik |
| 2 | **Artificial Neural Network (ANN)** | Supervised | 3 hidden layers, dropout |
| 3 | **LSTM (RNN)** | Supervised | Time-series, 10-step window |
| 4 | **K-Means Clustering** | Unsupervised | Segmentasi rezim pasar |
| 5 | **Backpropagation Manual** | Supervised | Implementasi dari scratch |

---

## 📁 Struktur Proyek

```
usdidr-predictor/
├── app/
│   ├── app.py                 # Flask application
│   └── templates/
│       ├── base.html
│       ├── index.html         # Beranda
│       ├── predict.html       # Form prediksi & hasil
│       ├── compare.html       # Komparasi model
│       └── about.html         # Info proyek
├── models/                    # Model terlatih
│   ├── scaler.pkl
│   ├── linear_regression.pkl
│   ├── ann_model.h5
│   ├── lstm_model.h5
│   ├── kmeans_model.pkl
│   ├── backpropagation_model.pkl
│   └── all_metrics.pkl
├── data/
│   └── usd_idr_daily.csv      # Dataset historis (2001–2025)
├── deploy/
│   ├── nginx.conf             # Nginx reverse-proxy config
│   ├── usdidr-predictor.service # Systemd service
│   └── deploy.sh              # One-shot VPS deploy script
├── train_models.py            # Script pelatihan semua model
├── wsgi.py                    # WSGI entry point
├── requirements.txt
├── Procfile
└── README.md
```

---

## 🛠️ Instalasi Lokal

### Prasyarat
- Python 3.10+
- pip

### Langkah

```bash
# 1. Clone repo
git clone https://github.com/YOUR_USERNAME/usdidr-predictor.git
cd usdidr-predictor

# 2. Buat virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependensi
pip install -r requirements.txt

# 4. Latih model (hanya perlu sekali)
python train_models.py

# 5. Jalankan aplikasi
python wsgi.py
# Buka: http://localhost:5001
```

---

## 🚀 Deploy ke VPS (.my.id)

### Persiapan
1. Beli domain `.my.id` (misal: `usdidr-predictor.my.id`)
2. Beli VPS Ubuntu 22.04 (min. 2 GB RAM untuk TensorFlow)
3. Arahkan DNS A record domain → IP VPS

### Deploy Otomatis

```bash
# SSH ke VPS
ssh user@YOUR_VPS_IP

# Edit REPO di deploy.sh terlebih dahulu
nano deploy/deploy.sh   # ganti YOUR_USERNAME

# Jalankan
bash deploy/deploy.sh
```

### Deploy Manual (Step by Step)

```bash
# 1. Install dependensi sistem
sudo apt update && sudo apt install -y python3.10-venv nginx certbot python3-certbot-nginx

# 2. Clone repo
sudo git clone https://github.com/YOUR_USERNAME/usdidr-predictor.git /var/www/usdidr-predictor
cd /var/www/usdidr-predictor

# 3. Virtual environment
python3.10 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 4. Train model
python train_models.py

# 5. Test gunicorn
gunicorn --chdir app app:app --bind 0.0.0.0:8000

# 6. Setup systemd
sudo cp deploy/usdidr-predictor.service /etc/systemd/system/
sudo systemctl enable usdidr-predictor
sudo systemctl start usdidr-predictor

# 7. Nginx
sudo cp deploy/nginx.conf /etc/nginx/sites-available/usdidr-predictor
sudo ln -s /etc/nginx/sites-available/usdidr-predictor /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx

# 8. SSL (setelah DNS propagasi ~5–30 menit)
sudo certbot --nginx -d usdidr-predictor.my.id
```

---

## 🔌 REST API

### POST `/api/predict`

```json
{
  "day": 15,
  "month": 6,
  "year": 2025,
  "dayofweek": 0,
  "lag_1": 16000,
  "lag_3": 15980,
  "lag_7": 15950,
  "lag_14": 15900,
  "lag_30": 15800,
  "rolling_mean_7": 15970,
  "rolling_mean_14": 15940,
  "rolling_mean_30": 15880,
  "rolling_std_7": 120,
  "rolling_std_14": 150,
  "rolling_std_30": 200
}
```

**Response:**
```json
{
  "status": "success",
  "predictions": {
    "linear_regression": 16012.34,
    "ann": 16048.72,
    "lstm": 16035.19,
    "backpropagation": 15998.61,
    "cluster": 1
  }
}
```

### GET `/api/status`
```json
{
  "status": "ok",
  "models": {
    "scaler": true,
    "linear_regression": true,
    "ann": true,
    "lstm": true,
    "kmeans": true,
    "backpropagation": true,
    "metrics": true
  }
}
```

---

## 📈 Fitur Input

| Fitur | Keterangan |
|-------|-----------|
| `day`, `month`, `year`, `dayofweek` | Komponen tanggal |
| `lag_1`, `lag_3`, `lag_7`, `lag_14`, `lag_30` | Nilai kurs N hari sebelumnya |
| `rolling_mean_7/14/30` | Rata-rata bergerak 7/14/30 hari |
| `rolling_std_7/14/30` | Standar deviasi bergerak 7/14/30 hari |

---

## 📦 Dataset

- **Sumber:** Yahoo Finance (USD/IDR)
- **Periode:** Juni 2001 – Oktober 2025
- **Jumlah:** ~6.100 baris
- **Kolom utama:** `Date`, `Open`, `High`, `Low`, `Close`, `Volume`

---

## 🧪 Troubleshooting

| Masalah | Solusi |
|---------|--------|
| `ModuleNotFoundError: tensorflow` | `pip install tensorflow==2.13.0` |
| `Model not found` | Jalankan `python train_models.py` |
| Port 5001 sudah dipakai | Ubah `PORT=5002` di environment |
| Gunicorn timeout | Naikkan `--timeout 180` di Procfile |
| RAM tidak cukup | TensorFlow butuh min. 2 GB; gunakan swap |

---

## 👤 Penulis

| | |
|---|---|
| **Nama** | *(Isi nama Anda)* |
| **NIM** | *(Isi NIM Anda)* |
| **Kelas** | *(Isi kelas Anda)* |
| **Mata Kuliah** | Praktikum Kecerdasan Buatan |

---

## 📄 Lisensi

MIT License — bebas digunakan untuk keperluan akademik.