# Klasifikasi Sampah Real-Time (Botol Plastik vs Kardus)

Tugas Computer Vision — sistem klasifikasi sampah biner memakai MobileNetV2 (PyTorch) + OpenCV.

## Isi Folder

```
klasifikasi-sampah/
├── LAPORAN.md            # Laporan lengkap (Latar Belakang, Metode, dll)
├── train.py              # Bagian 1: training model + confusion matrix
├── realtime_webcam.py    # Bagian 2: klasifikasi real-time via webcam
├── requirements.txt      # Daftar library yang perlu di-install
├── README.md             # File ini
└── dataset/
    ├── botol_plastik/    # taruh 50-100 foto botol plastik di sini
    └── kardus/           # taruh 50-100 foto kardus di sini
```

## Langkah Pemakaian

1. **Install library:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Isi dataset.** Masukkan foto ke `dataset/botol_plastik/` dan `dataset/kardus/`
   (masing-masing 50–100 gambar). Bisa foto sendiri pakai HP, atau pakai subset TrashNet.

3. **Latih model** (menghasilkan `model_sampah.pth` + `confusion_matrix.png`):
   ```bash
   python train.py
   ```

4. **Jalankan webcam:**
   ```bash
   python realtime_webcam.py
   ```
   Arahkan objek ke kamera. Tekan **`q`** untuk keluar.

## Catatan

- Kalau belum punya GPU, tidak masalah — program otomatis pakai CPU. MobileNetV2 ringan,
  jadi tetap lancar untuk demo.
- Kalau webcam tidak terbuka, ganti `cv2.VideoCapture(0)` menjadi `cv2.VideoCapture(1)`
  di `realtime_webcam.py` (kadang index kamera berbeda).
- Model hanya mengenal 2 kelas. Kalau kamera diarahkan ke benda lain, model tetap akan
  menebak salah satu dari dua kelas itu (ini wajar untuk klasifikasi biner sederhana).
