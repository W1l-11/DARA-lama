# D.A.R.A — Dynamic Adaptive Risk Advisor
### Hackathon Dig Daya × Penguatan Ketahanan dan Inovasi Keuangan
**Tema:** Memperluas Investor Ritel · **Kategori:** Rekomendasi Produk Keuangan & Analisis Risiko

---

## Latar Belakang

Indonesia mencatat pertumbuhan investor ritel 3× lipat sejak 2019 menjadi **12,7 juta investor** — namun lebih dari **85% tidak memiliki strategi manajemen risiko yang terstruktur**. Akibatnya, mereka rentan mengalami kerugian besar saat volatilitas pasar meningkat, seperti yang terjadi saat pandemi COVID-19 (IHSG turun 38% dalam 5 minggu) dan siklus kenaikan suku bunga 2022.

Produk investasi digital yang ada (Bibit, Bareksa, Ajaib) sudah berhasil memperluas akses, namun belum memberikan **analisis risiko real-time yang dipersonalisasi** — gap inilah yang D.A.R.A isi.

---

## Solusi: D.A.R.A

D.A.R.A adalah **penasihat risiko investasi berbasis AI** yang menggabungkan tiga lapisan analisis:

```
Lapisan 1 — Risiko Kuantitatif   : GARCH(1,1) + CVaR 95%/99%
Lapisan 2 — Sentimen Berita AI   : FinBERT + Gaussian Mixture Model
Lapisan 3 — Optimasi Portofolio  : Hierarchical Risk Parity (HRP)
            ↓
Rekomendasi alokasi reksa dana dalam bahasa yang dipahami investor ritel
```

### Keunggulan vs Kompetitor

| Fitur | D.A.R.A | Bibit | Bareksa |
|-------|---------|-------|---------|
| Analisis volatilitas GARCH real-time | ✅ | ❌ | ❌ |
| Sentimen berita dengan FinBERT | ✅ | ❌ | ❌ |
| CVaR dalam nominal Rupiah | ✅ | ❌ | ❌ |
| "Cuaca Pasar" untuk investor awam | ✅ | ❌ | ❌ |
| Optimasi portofolio HRP | ✅ | Partial | ❌ |

---

## Arsitektur Teknis

```
┌─────────────────────────────────────────────────────────┐
│                    dara_week4.html                       │
│              UI Ritel (Investor Awam)                    │
│  Cuaca Pasar · CVaR Rupiah · Reksa Dana · Backtesting   │
└────────────────────┬────────────────────────────────────┘
                     │ REST API (Flask)
┌────────────────────▼────────────────────────────────────┐
│                   dara_server.py                         │
│  /api/analyze · /api/backtest · /api/refresh-sentiment  │
└──────┬──────────────────────────────┬───────────────────┘
       │                              │
┌──────▼──────┐               ┌───────▼──────────────────┐
│ dara_week1  │               │      dara_week3.py        │
│             │               │                           │
│ Data Market │               │ RiskRegimeClassifier      │
│ GARCH(1,1)  │──────────────▶│ (GARCH+Sentiment+Mom+Corr)│
│ CVaR/VaR    │               │                           │
│ 5 Tahun     │               │ HRPOptimizer              │
└─────────────┘               │ (Hierarchical Risk Parity)│
                              └───────────┬──────────────┘
                                          │
                              ┌───────────▼──────────────┐
                              │  sentiment_analysis.py    │
                              │                           │
                              │  NewsAPI → FinBERT        │
                              │  Gaussian Mixture Model   │
                              │  Bull/Bear Phase Detector │
                              └──────────────────────────┘
```

### Komponen & Algoritma

**`dara_week1.py` — Fondasi Data & Mesin Risiko**
- Download data IHSG, SBN, Pasar Uang (Yahoo Finance, 5 tahun)
- GARCH(1,1): σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}
- CVaR (Expected Shortfall) historis pada confidence level 95% dan 99%
- Menghasilkan GARCH time-series untuk visualisasi

**`sentiment_analysis.py` — Mesin Sentimen AI**
- Fetch berita keuangan via NewsAPI (keyword discovery dari `keyword_discovery.py`)
- FinBERT (ProsusAI) untuk klasifikasi sentimen per artikel
- Gaussian Mixture Model untuk deteksi fase Bull/Bear
- Output: `avg_sentiment_score`, `fear_greed_index`, `dominant_market_phase`

**`dara_week3.py` — Mesin Rekomendasi**
- `RiskRegimeClassifier`: menggabungkan 4 sinyal dengan bobot berbeda
  - GARCH volatility norm (35%) — sinyal paling leading
  - FinBERT sentiment score (30%) — narratif pasar
  - Price momentum z-score (20%) — konfirmasi tren
  - Correlation regime (15%) — tail risk diversifikasi
- `HRPOptimizer`: Hierarchical Risk Parity dari scratch (scipy)
  - Distance matrix → Ward linkage → Quasi-diagonalization → Recursive bisection
- `SentimentBridge`: abstraksi lapisan sentimen dengan cache 30 menit

**`dara_server.py` — REST API**
- Flask server dengan CORS support
- 8 endpoint termasuk `/api/backtest` (simulasi historis vs IHSG)
- Sentiment cache dengan TTL 30 menit dan refresh manual

---

## Hasil Backtesting

Simulasi 5 tahun dengan regime detection rolling-60-hari (sentimen netral/baseline):

| Metrik | IHSG Buy & Hold | D.A.R.A Adaptive |
|--------|-----------------|------------------|
| Volatilitas Tahunan | 16.8% | ~5.2% |
| Reduksi Volatilitas | — | **69%** |
| Return saat Krisis | -8.8% | -2.8% |
| Proteksi Krisis | — | **+6pp** |

> *Catatan: Backtesting menggunakan data simulasi historis. Bukan jaminan hasil masa depan.*

---

## Instalasi & Menjalankan

### Prasyarat
- Python 3.10+
- pip

### Langkah

```bash
# 1. Clone atau ekstrak project
cd dara_project/

# 2. Install dependensi
pip install -r requirements.txt

# 3. Set API key (opsional — untuk FinBERT live)
# Edit .env:
# NEWS_API_KEY=your_newsapi_key_here

# 4. Jalankan server
python dara_server.py

# 5. Buka browser
# http://localhost:5000          → UI Ritel (investor awam)
# http://localhost:5000/classic  → UI Teknikal
```

### Mode Offline
Aplikasi berjalan penuh tanpa internet menggunakan data simulasi built-in. Ketika `yfinance` tersedia, data otomatis diambil live dari Yahoo Finance.

---

## API Endpoints

| Endpoint | Method | Deskripsi |
|----------|--------|-----------|
| `/` | GET | Dashboard UI Ritel |
| `/classic` | GET | Dashboard UI Teknikal |
| `/api/analyze?scenario=X` | GET | Pipeline lengkap (JSON) |
| `/api/backtest` | GET | Simulasi historis vs IHSG |
| `/api/health` | GET | Status engine & koneksi |
| `/api/sensitivity` | GET | Semua skenario sekaligus |
| `/api/refresh-sentiment` | GET | Paksa refresh FinBERT |
| `/api/sentiment-status` | GET | Status cache sentimen |

**Skenario valid:** `crisis` · `bearish` · `moderate` · `bullish` · `euphoria`

---

## Roadmap Komersialisasi

| Fase | Fitur | Timeline |
|------|-------|----------|
| MVP (saat ini) | Core engine + UI ritel | ✅ Selesai |
| v1.1 | Integrasi NAV reksa dana live (OJK API) | Q2 2025 |
| v1.2 | Notifikasi push saat regime berubah | Q3 2025 |
| v2.0 | White-label untuk platform sekuritas | Q4 2025 |
| v3.0 | Personalisasi berbasis profil risiko OJK | 2026 |

---

## Disclaimer

D.A.R.A adalah alat bantu pengambilan keputusan (*decision-support tool*), bukan layanan investasi berlisensi OJK. Rekomendasi dihasilkan oleh algoritma AI dan **bukan merupakan saran investasi resmi**. Selalu konsultasikan keputusan investasi Anda dengan perencana keuangan berlisensi. Investasi mengandung risiko kehilangan modal.

Proyek ini dibuat dalam konteks Hackathon Dig Daya 2025 dan dirancang sesuai semangat sandbox inovasi OJK.

---

## Tim

Dibuat untuk **Hackathon Dig Daya × Penguatan Ketahanan dan Inovasi Keuangan 2025**
Kategori: *Rekomendasi Produk Keuangan dan Analisis Risiko*

---

*"Demokratisasi manajemen risiko institusional untuk 12,7 juta investor ritel Indonesia."*
