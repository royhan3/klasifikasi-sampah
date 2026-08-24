# LAPORAN TUGAS COMPUTER VISION
## Klasifikasi Sampah (Botol Plastik vs Kardus) secara Real-Time Menggunakan Webcam

---

## LATAR BELAKANG

### 1. Apa masalahnya?

Di lingkungan kampus maupun rumah tangga, sampah anorganik seperti **botol plastik** dan **kardus** menumpuk setiap hari. Idealnya sampah-sampah ini dipilah sebelum dibuang, tapi kenyataannya pemilahan sering dilakukan secara manual: seseorang harus mengambil satu per satu sampah, melihatnya, lalu memutuskan masuk tempat sampah yang mana.

Proses manual seperti ini **memakan waktu, membosankan, dan tidak konsisten**. Ketika petugas lelah atau terburu-buru, botol plastik dan kardus akhirnya tercampur begitu saja dalam satu wadah. Akibatnya, tumpukan sampah anorganik yang seharusnya bisa didaur ulang malah jadi bercampur aduk dan sulit diproses.

### 2. Kenapa masalahnya penting untuk diatasi?

Pemilahan yang salah **menghambat proses daur ulang** secara langsung. Ada dua kerugian utama:

- **Kualitas daur ulang kertas rusak.** Kalau botol plastik (apalagi yang masih ada sisa air atau minuman) tercampur dengan kardus, kertas dan kardus jadi basah, kotor, atau terkontaminasi. Kertas yang sudah terkontaminasi susah didaur ulang dan kualitas hasilnya turun drastis.
- **Plastik bernilai tinggi berakhir sia-sia di TPA.** Botol plastik (khususnya PET) sebenarnya punya nilai jual dan bisa didaur ulang berkali-kali. Tapi kalau tercampur sampah lain dan tidak terpilah, plastik ini malah ikut terbuang ke Tempat Pembuangan Akhir (TPA) begitu saja.

Karena itu, **pemilahan otomatis di hulu** (di titik awal sampah dibuang) menjadi sangat penting. Semakin awal sampah dipilah dengan benar, semakin tinggi nilai daur ulang yang bisa diselamatkan.

### 3. Apa tantangan untuk mengatasi masalah tersebut?

Membangun sistem klasifikasi sampah otomatis dari kamera itu tidak sesederhana kelihatannya. Tantangan utamanya:

- **Variasi bentuk sampah.** Kardus bisa utuh, penyok, terlipat, atau sobek. Botol bisa penuh, kosong, gepeng, atau tanpa label. Model harus tetap mengenali objek walaupun bentuknya berubah-ubah.
- **Kondisi pencahayaan yang berubah-ubah.** Webcam menangkap gambar di ruangan dengan cahaya yang tidak selalu sama — kadang terang, kadang remang, kadang ada bayangan. Ini bisa mengecoh model.
- **Keterbatasan spek perangkat.** Sistem ini dijalankan di laptop biasa (bukan server dengan GPU mahal). Jadi model tidak boleh terlalu berat, karena harus bisa memproses banyak frame per detik secara **real-time** tanpa lag.

### 4. Apa kontribusi/tujuan penelitiannya?

Tujuan proyek ini adalah **membangun prototipe sistem klasifikasi sampah biner (2 kelas: botol plastik vs kardus)** dengan karakteristik:

- **Ringan** — memakai arsitektur MobileNetV2 yang memang dirancang untuk perangkat terbatas.
- **Sederhana** — kodenya mudah dipahami mahasiswa, tidak berlebihan.
- **Real-time** — mampu berjalan lancar langsung dari webcam laptop.
- **Cukup akurat** — akurasinya memadai untuk skala laboratorium / demo tugas kuliah (bukan produksi industri).

Singkatnya, proyek ini adalah bukti konsep (*proof of concept*) bahwa pemilahan sampah otomatis bisa dibuat dengan alat sederhana dan terjangkau.

---

## METODE PENELITIAN

Berikut penjelasan singkat teori dan langkah teknis dari setiap tahap yang kami lakukan.

### 1. Akuisisi Data / Citra

**Teori singkat:** Model deep learning butuh contoh gambar untuk belajar. Semakin banyak dan bervariasi datanya, biasanya semakin bagus. Tapi untuk tugas ini kita cukup pakai dataset kecil.

**Langkah teknis:**
- Kita buat **dataset lokal sederhana**: foto-foto botol plastik dan kardus pakai HP atau webcam, masing-masing kelas **50–100 gambar**.
- Alternatif: pakai subset dari dataset publik seperti **TrashNet** (dataset foto sampah yang sudah dikelompokkan per kategori).

> **Catatan implementasi:** Pada proyek ini kami memakai dataset publik **TrashNet** (diunduh dari Kaggle: `asdasdasasdas/garbage-classification`), lalu mengambil dua kelas yang relevan: `plastic` (**482 gambar**) dan `cardboard` (**403 gambar**). Detail angka dan performanya ada di bagian *Hasil dan Pembahasan*.

- Gambar diletakkan dalam struktur folder seperti ini (nama folder = nama kelas):

```
dataset/
├── botol_plastik/
│   ├── foto1.jpg
│   ├── foto2.jpg
│   └── ...
└── kardus/
    ├── foto1.jpg
    ├── foto2.jpg
    └── ...
```

Struktur folder ini penting karena nanti kita pakai `torchvision.datasets.ImageFolder`, yang otomatis membaca nama folder sebagai label kelas.

### 2. Preproses Citra

**Teori singkat:** Sebelum masuk ke model, semua gambar harus diseragamkan dulu. Model tidak bisa menerima gambar dengan ukuran atau format acak — semuanya harus dalam bentuk yang sama.

**Langkah teknis:**
- **Resize** setiap gambar menjadi **224 × 224 piksel** (ini ukuran input standar untuk MobileNetV2).
- **Konversi ke Tensor** — mengubah gambar (yang tadinya format PIL/array) menjadi tensor PyTorch, sekaligus mengubah nilai piksel dari rentang 0–255 menjadi 0–1.
- **Normalisasi RGB** — menyetel nilai piksel tiap channel (Merah, Hijau, Biru) memakai *mean* dan *standard deviation* dari dataset ImageNet:
  - mean = `[0.485, 0.456, 0.406]`
  - std = `[0.229, 0.224, 0.225]`

  Kenapa pakai angka ImageNet? Karena MobileNetV2 kita adalah model *pre-trained* yang dulu dilatih di ImageNet, jadi kita samakan cara normalisasinya agar model "nyambung".

### 3. Augmentasi

**Teori singkat:** Augmentasi adalah trik memperbanyak variasi data **tanpa** menambah foto manual. Caranya dengan sedikit memodifikasi gambar yang sudah ada (dibalik, diputar, dll). Ini membantu model jadi lebih tahan banting terhadap variasi dunia nyata dan mengurangi *overfitting* (hafal data, tapi gagal di data baru).

**Langkah teknis (augmentasi sederhana):**
- **RandomHorizontalFlip** — membalik gambar secara horizontal (seperti dilihat di cermin) secara acak. Berguna karena botol/kardus bisa menghadap ke kiri atau ke kanan.
- **RandomRotation(15)** — memutar gambar secara acak sampai ±15 derajat. Berguna karena sampah di depan kamera jarang benar-benar tegak lurus.

Augmentasi ini **hanya diterapkan pada data latih (training)**, bukan pada data uji (validasi), supaya evaluasi tetap adil.

### 4. Training Model

**Teori singkat:** Kita tidak melatih model dari nol (itu butuh jutaan gambar dan waktu lama). Kita pakai **Transfer Learning**: mengambil MobileNetV2 yang sudah pintar mengenali objek umum, lalu kita "ajari ulang" bagian akhirnya saja untuk tugas kita (botol vs kardus).

**Langkah teknis:**
- **Arsitektur:** `MobileNetV2` versi *pre-trained* (bobotnya sudah dilatih di ImageNet).
- **Modifikasi output layer:** layer klasifikasi terakhir MobileNetV2 aslinya mengeluarkan 1000 kelas (karena ImageNet). Kita ganti menjadi **2 kelas** saja (botol plastik & kardus).
- **Membekukan (freeze) feature extractor:** bagian ekstraksi fitur kita kunci supaya tidak ikut berubah. Jadi kita hanya melatih layer terakhir. Efeknya: **training jauh lebih cepat** dan cocok untuk dataset kecil.
- **Loss function:** `CrossEntropyLoss` — standar untuk masalah klasifikasi.
- **Optimizer:** `Adam` — optimizer yang praktis dan cepat konvergen.
- **Jumlah epoch:** sedikit saja, sekitar **5–10 epoch**, supaya proses training singkat dan tidak membebani laptop.

### 5. Metrik Evaluasi

**Teori singkat:** Akurasi saja kadang menipu. Kita ingin tahu **di mana** model salah. Untuk itu kita pakai **Confusion Matrix**, yaitu tabel yang membandingkan tebakan model dengan jawaban sebenarnya.

**Istilah dalam Confusion Matrix (untuk klasifikasi biner):**

| Istilah | Arti |
|---|---|
| **True Positive (TP)** | Kelas positif ditebak benar (mis. botol ditebak botol) |
| **True Negative (TN)** | Kelas negatif ditebak benar (mis. kardus ditebak kardus) |
| **False Positive (FP)** | Sebenarnya negatif, tapi ditebak positif (kardus ditebak botol) |
| **False Negative (FN)** | Sebenarnya positif, tapi ditebak negatif (botol ditebak kardus) |

**Langkah teknis:**
- Setelah training, model dijalankan pada data validasi.
- Hasil tebakan dan label asli dikumpulkan, lalu dihitung memakai `sklearn.metrics.confusion_matrix`.
- Matriks divisualisasikan sebagai *heatmap* memakai `seaborn` (atau `matplotlib`) agar mudah dibaca.

Dari confusion matrix ini kita bisa lihat, misalnya: "Model bagus mengenali kardus, tapi sering salah menebak botol gepeng sebagai kardus." Informasi seperti ini tidak terlihat kalau kita hanya melihat angka akurasi.

---

## KODE PROGRAM (PYTHON)

Program dibagi menjadi 2 file terpisah:

- **`train.py`** → Bagian 1: melatih model + membuat Confusion Matrix.
- **`realtime_webcam.py`** → Bagian 2: menjalankan klasifikasi real-time lewat webcam.

Penjelasan lengkap tiap baris ada langsung di dalam file kodenya (dalam Bahasa Indonesia). Lihat file `train.py` dan `realtime_webcam.py`.

### Cara Menjalankan

1. **Install library yang dibutuhkan:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Siapkan dataset** di folder `dataset/botol_plastik/` dan `dataset/kardus/` (masing-masing 50–100 gambar).

3. **Latih model** (jalankan sekali, akan menghasilkan file `model_sampah.pth` dan gambar `confusion_matrix.png`):
   ```bash
   python train.py
   ```

4. **Jalankan klasifikasi real-time** lewat webcam:
   ```bash
   python realtime_webcam.py
   ```
   Arahkan botol/kardus ke kamera. Tekan tombol **`q`** untuk keluar.

---

## HASIL DAN PEMBAHASAN

### 1. Dataset yang Digunakan

Implementasi memakai dataset **TrashNet** (Kaggle: `asdasdasasdas/garbage-classification`), dengan rincian:

| Kelas | Folder asal | Jumlah gambar |
|---|---|---|
| Botol plastik | `plastic` | 482 |
| Kardus | `cardboard` | 403 |
| **Total** | | **885** |

Data dibagi otomatis oleh program menjadi **80% data latih (708 gambar)** dan **20% data validasi (177 gambar)**.

### 2. Proses Training

Model MobileNetV2 (feature extractor dibekukan, hanya layer klasifikasi yang dilatih) dilatih selama **5 epoch**. Perkembangan loss dan akurasi latih:

| Epoch | Loss | Akurasi Latih |
|---|---|---|
| 1 | 0.3933 | 81.78% |
| 2 | 0.1899 | 93.64% |
| 3 | 0.1455 | 95.06% |
| 4 | 0.1240 | 94.92% |
| 5 | 0.1076 | 96.47% |

Loss terus menurun dan akurasi meningkat stabil — tanda proses training berjalan sehat tanpa gejala *overfitting* yang parah.

### 3. Confusion Matrix & Evaluasi

Diuji pada 177 gambar data validasi, model menghasilkan confusion matrix berikut (lihat juga file `confusion_matrix.png`):

| | Prediksi: Plastik | Prediksi: Kardus |
|---|---|---|
| **Asli: Plastik** | **92** (TP) | 1 (FN) |
| **Asli: Kardus** | 5 (FP) | **79** (TN) |

Dengan botol plastik sebagai kelas positif:
- **True Positive (TP) = 92** — botol plastik ditebak benar sebagai plastik
- **True Negative (TN) = 79** — kardus ditebak benar sebagai kardus
- **False Positive (FP) = 5** — kardus salah ditebak sebagai plastik
- **False Negative (FN) = 1** — botol plastik salah ditebak sebagai kardus

Metrik per kelas:

| Kelas | Precision | Recall | F1-score |
|---|---|---|---|
| Botol plastik | 0.95 | 0.99 | 0.97 |
| Kardus | 0.99 | 0.94 | 0.96 |
| **Akurasi total** | | | **97%** |

### 4. Pengujian Real-Time dengan Kamera (Live Demo)

Selain evaluasi pada data validasi, sistem juga diuji secara **langsung (real-time)** dengan mengarahkan objek nyata ke kamera pada kondisi pencahayaan ruangan biasa (sesuai tantangan yang disebut di Latar Belakang). Berikut dua contoh hasil pengujiannya:

**a. Uji objek kardus**

![Deteksi kardus secara real-time](bukti_kardus.png)

Sebuah kotak kardus diarahkan ke kamera. Sistem mendeteksinya dengan benar sebagai **"Kardus (92%)"** — keyakinan tinggi meski posisi objek miring dan ada pantulan cahaya.

**b. Uji objek plastik**

![Deteksi plastik secara real-time](bukti_plastik.png)

Sebuah wadah/botol plastik bening diarahkan ke kamera. Sistem mendeteksinya dengan benar sebagai **"Plastik (71%)"**. Keyakinan sedikit lebih rendah (71%) karena objek transparan dan pencahayaan yang menyilaukan membuat teksturnya kurang tegas — ini persis sesuai tantangan variasi pencahayaan yang sudah diantisipasi sejak awal.

Kedua pengujian ini membuktikan bahwa model tidak hanya bekerja pada gambar dataset, tetapi juga **mampu mengklasifikasikan objek nyata secara langsung** melalui kamera, sesuai tujuan utama proyek.

### 5. Pembahasan

- Model mencapai **akurasi 97%** pada data validasi — sangat memadai untuk prototipe skala laboratorium.
- **Recall botol plastik = 0.99**, artinya hampir semua botol plastik berhasil dikenali (hanya 1 yang terlewat). Ini bagus karena tujuan utama kita menyelamatkan plastik bernilai tinggi.
- Kesalahan terbesar ada pada **5 gambar kardus yang tertebak sebagai plastik (FP)**. Ini masuk akal: sebagian kardus punya permukaan halus/mengkilap atau warna terang yang secara visual menyerupai plastik.
- Karena feature extractor dibekukan, training selesai hanya dalam beberapa menit di CPU dan ukuran model tetap ringan (~9 MB), sesuai tujuan agar bisa berjalan **real-time di laptop biasa**.

---

## KESIMPULAN

Proyek ini berhasil menunjukkan bahwa sistem klasifikasi sampah biner (botol plastik vs kardus) dapat dibangun secara **sederhana, ringan, dan real-time** menggunakan MobileNetV2 (transfer learning) dan OpenCV. Dengan dataset TrashNet (885 gambar) dan training singkat hanya 5 epoch, model mencapai **akurasi 97%** pada data validasi dan mampu membedakan dua kelas sampah langsung dari webcam laptop. Kesalahan yang tersisa (terutama kardus mengkilap yang tertebak plastik) tergolong wajar dan bisa diperbaiki dengan menambah variasi data. Prototipe ini membuktikan bahwa pemilahan sampah otomatis di hulu bisa dibangun dengan alat sederhana dan terjangkau, serta membuka jalan menuju sistem yang lebih besar di masa depan.
