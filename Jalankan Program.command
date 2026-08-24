#!/bin/bash
# Pintasan klik-dua-kali untuk menjalankan deteksi sampah.
# Klik dua kali file ini di Finder -> Terminal otomatis kebuka & program jalan.

cd "$(dirname "$0")"          # pindah ke folder tempat file ini berada

echo "==================================================="
echo "   KLASIFIKASI SAMPAH - Botol Plastik vs Kardus"
echo "==================================================="
echo ""
echo "[1/2] Mengecek kamera yang tersedia..."
.venv/bin/python cek_kamera.py
echo ""
echo "[2/2] Menjalankan deteksi dengan kamera index 0..."
echo "      (arahkan botol/kardus ke kamera, tekan 'q' di jendela video untuk keluar)"
echo ""
.venv/bin/python realtime_webcam.py 0

echo ""
echo "Program selesai. Jendela ini boleh ditutup."
