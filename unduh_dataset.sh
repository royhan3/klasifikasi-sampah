#!/bin/bash
# =============================================================================
# Unduh dataset TrashNet dari Kaggle & rapikan ke folder dataset/
# Dataset: asdasdasasdas/garbage-classification (kelas cardboard & plastic)
# -----------------------------------------------------------------------------
# SYARAT: file ~/.kaggle/kaggle.json (token API Kaggle) sudah terpasang.
# CARA PAKAI:  bash unduh_dataset.sh
# =============================================================================
set -e                                   # berhenti kalau ada perintah yang gagal
cd "$(dirname "$0")"                      # pindah ke folder skrip ini berada

VENV=".venv/bin"                         # lokasi python/kaggle di virtual environment
DATASET="asdasdasasdas/garbage-classification"

# 1) Cek token dulu
if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
  echo "ERROR: ~/.kaggle/kaggle.json tidak ditemukan. Pasang token Kaggle dulu."
  exit 1
fi
chmod 600 "$HOME/.kaggle/kaggle.json"    # kaggle butuh izin file yang ketat

# 2) Unduh + ekstrak ke folder sementara
echo "Mengunduh dataset dari Kaggle..."
mkdir -p _kaggle_tmp
"$VENV/kaggle" datasets download -d "$DATASET" -p _kaggle_tmp --unzip

# 3) Cari folder 'cardboard' dan 'plastic' (tahan terhadap struktur folder bertingkat)
CARD=$(find _kaggle_tmp -type d -iname cardboard | head -1)
PLAS=$(find _kaggle_tmp -type d -iname plastic   | head -1)
echo "Folder kardus  : $CARD"
echo "Folder plastik : $PLAS"

# 4) Salin gambar ke folder dataset kita
mkdir -p dataset/kardus dataset/botol_plastik
cp "$CARD"/* dataset/kardus/
cp "$PLAS"/* dataset/botol_plastik/

# 5) Bersihkan folder sementara
rm -rf _kaggle_tmp

# 6) Laporan hasil
echo "--- SELESAI ---"
echo "Jumlah gambar kardus       : $(ls dataset/kardus | wc -l | tr -d ' ')"
echo "Jumlah gambar botol_plastik: $(ls dataset/botol_plastik | wc -l | tr -d ' ')"
