# =============================================================================
# CEK KAMERA — cari tahu kamera aktif ada di index berapa
# -----------------------------------------------------------------------------
# Berguna untuk menemukan nomor iPhone (Continuity Camera), yang sering
# TIDAK di index 0. Jalankan: .venv/bin/python cek_kamera.py
# Lalu pakai nomor yang "BISA DIBUKA" tadi di realtime_webcam.py.
# =============================================================================
import cv2

print("Mengecek kamera di index 0 sampai 3...\n")
tersedia = []

for i in range(4):                          # cek index 0,1,2,3
    cap = cv2.VideoCapture(i)               # coba buka kamera ke-i
    if cap.isOpened():                      # kalau berhasil dibuka
        ret, frame = cap.read()             # coba ambil 1 frame
        if ret:
            h, w = frame.shape[:2]          # ukuran gambar (untuk info saja)
            print(f"  index {i}: BISA DIBUKA  (resolusi {w}x{h})")
            tersedia.append(i)
        else:
            print(f"  index {i}: terbuka tapi tidak menghasilkan gambar")
        cap.release()                       # tutup lagi
    else:
        print(f"  index {i}: tidak ada kamera")

print()
if tersedia:
    print(f"Kamera tersedia di index: {tersedia}")
    print(f"Pakai salah satunya, contoh:  .venv/bin/python realtime_webcam.py {tersedia[-1]}")
else:
    print("Tidak ada kamera terdeteksi. Pastikan iPhone terhubung (Continuity Camera)")
    print("dan izin Kamera untuk Terminal sudah diberikan di System Settings.")
