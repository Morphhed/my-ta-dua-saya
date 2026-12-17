## Repository ini lanjutan dari TA 1 [my-ta-saya](https://github.com/Morphhed/my-TA-saya)

# Panduan utama TA 2 — Perbandingan backbone SimCLR + CBAM

Simpan panduan ini di `C:\TA\malhari + anno\README.md`. Kode TA 1 tetap di `kodings\malhari_plus_anno`. Ketiga folder metode TA 2 diletakkan sejajar di dalam `kodings`. Data dan keluaran eksperimen berada di root `malhari + anno` beserta subfoldernya.

## 1. Struktur folder

Contoh lokasi Windows mengikuti folder data pada tangkapan layar.

```text
C:\TA\malhari + anno\
├── README.md                    # Panduan utama TA 2 ini
├── data\                        # Folder lama, dipertahankan
├── Evaluasi\                   # Folder lama, dipertahankan
├── hasil\                      # Folder lama, dipertahankan
├── kodings\
│   ├── malhari_plus_anno\        # Kode TA 1 yang sudah ada
│   │   └── ...
│   ├── ...                      # Kode lain jika ada
│   ├── resnet50\
│   │   ├── backbone.py
│   │   ├── config.py
│   │   ├── train.py
│   │   └── ...
│   ├── densenet121\
│   │   ├── backbone.py
│   │   ├── config.py
│   │   ├── train.py
│   │   └── ...
│   └── efficientnet_b0\
│       ├── backbone.py
│       ├── config.py
│       ├── train.py
│       └── ...
├── train\
│   ├── Normal\
│   └── Abnormal\
├── test\
│   ├── Normal\
│   └── Abnormal\
├── dataset_patches_simclr\     # Patch bersama
└── runs_ta2\                   # Dibuat saat eksperimen berjalan
    ├── resnet50\
    ├── densenet121\
    └── efficientnet_b0\
```

Ekstrak paket tiga backbone ke dalam `C:\TA\malhari + anno\kodings`. Setiap folder metode harus langsung berisi file Python. Folder `malhari_plus_anno` milik TA 1 tetap di tempat semula. Hindari menimpa kode dan hasil TA 1.

Folder `runs_ta2` memisahkan hasil tiap metode di bawah root dataset. File epoch, log TensorBoard, checkpoint, dan hasil evaluasi disimpan di dalamnya. Folder `data`, `Evaluasi`, dan `hasil` milik TA 1 tetap dipertahankan jika sudah ada.

README lokal `README_TA2.md` juga tersedia di setiap folder metode. Panduan ini merangkum ketiganya.

## 2. Konfigurasi sebelum menjalankan

Di ketiga file `config.py` dalam folder metode, samakan lokasi root dataset dengan lokasi sebenarnya. Untuk contoh pada gambar, ubah menjadi

```python
EXTERNAL_DRIVE = r"C:\TA\malhari + anno"
```

Paket ZIP yang diberikan sebelumnya masih memakai lokasi `E:\batch 8\SSL CERVIX V2\malhari + anno`. Sesuaikan jika lokasi sebenarnya berbeda.

`train` berisi data development dan `test` berisi data uji terpisah. Nama folder kelas harus tepat `Normal` dan `Abnormal`. Untuk pembagian yang digunakan sebelumnya, periksa kembali jumlah 532 development dan 134 test. Gunakan pembagian yang sama pada ketiga backbone.

`PATCH_DATA_DIR` mengarah ke `C:\TA\malhari + anno\dataset_patches_simclr`. `RUN_DIR` mengarah ke `C:\TA\malhari + anno\runs_ta2\<backbone>`. Pengaturan ini berlaku meski perintah Python dijalankan dari folder metode. Jangan mengisi `EXTERNAL_DRIVE` dengan lokasi `kodings` atau `malhari_plus_anno`. Samakan pengaturan eksperimen di ketiga `config.py`.

Gunakan environment Python dengan PyTorch dan torchvision yang saling kompatibel. Dependensi lain tercantum di `requirements.txt` tiap folder. Jika memakai GPU, pilih instalasi PyTorch yang sesuai dengan CUDA dan perangkatmu.

Jika belum memiliki environment, buat dari PowerShell di folder `kodings`. Pasang PyTorch dan torchvision yang sesuai untuk perangkatmu sebelum memasang dependensi lainnya.

```powershell
Set-Location 'C:\TA\malhari + anno\kodings'
python -m venv .venv_ta2
.\.venv_ta2\Scripts\Activate.ps1
# Pasang PyTorch dan torchvision sesuai perangkat, lalu
python -m pip install -r .\resnet50\requirements.txt
```

## 3. Rancangan eksperimen

SimCLR melakukan pre-training dari inisialisasi acak menggunakan patch development. Setiap backbone menghasilkan representasi yang diteruskan ke projection head 512 → 512 → 128. Setelah pre-training, encoder digunakan untuk fine-tuning dengan CBAM, global average pooling, dan FC dua kelas. KNN mengevaluasi representasi encoder yang dibekukan.

| Backbone | Fitur encoder | Bagian awal | Bagian tengah | Bagian akhir untuk FT-B |
| --- | ---: | --- | --- | --- |
| ResNet-50 | 2048 | stem, layer1–2 | layer3 | layer4 |
| DenseNet-121 | 1024 | stem, denseblock1–2, transition1–2 | denseblock3, transition3 | denseblock4, norm5 |
| EfficientNet-B0 | 1280 | features[0:4] | features[4:7] | features[7:9] |

Pembagian bagian akhir mengikuti struktur masing-masing arsitektur. Jumlah parameter yang dilatih pada FT-B dapat berbeda.

### Ablasi A, B, dan C

| Strategi | Perintah | Parameter yang dilatih setelah warm-up |
| --- | --- | --- |
| FT-A | `frozen` | CBAM dan FC |
| FT-B | `partial` | Bagian akhir backbone, CBAM, dan FC |
| FT-C | `full` | Seluruh backbone, CBAM, dan FC |

Pada FT-A dan FT-B, statistik berjalan BatchNorm backbone dibekukan. Pada FT-B, parameter affine BatchNorm di bagian akhir tetap dapat diperbarui. Pada fase kedua FT-C, BatchNorm mengikuti mode training. Ketiganya menggunakan warm-up CBAM dan FC selama 5 epoch, kemudian fase kedua hingga total 50 epoch sesuai kode.

Pada FT-C dan baseline fase kedua, learning rate backbone untuk bagian awal, tengah, dan akhir berturut-turut 1e-6, 5e-6, dan 1e-5. CBAM memakai 1e-4 dan FC 3e-4. Pada FT-B bagian akhir memakai 1e-5.

### Baseline

Baseline setiap backbone menggunakan bobot ImageNet torchvision, CBAM, dan FC. Baseline memiliki warm-up 5 epoch, kemudian full fine-tuning hingga total 50 epoch. Jalankan dengan perintah `baseline` di folder backbone terkait. Baseline tidak memerlukan checkpoint SimCLR.

| Pertanyaan penelitian | Baseline yang dijalankan |
| --- | --- |
| Apakah pipeline SimCLR lebih baik daripada transfer ImageNet untuk tiap backbone? | Baseline ResNet-50, DenseNet-121, dan EfficientNet-B0. |
| Bagaimana perbandingan tiga backbone dengan SimCLR pada protokol yang sama? | Bandingkan ketiga hasil SimCLR dengan strategi yang sama. Baseline ImageNet dapat dijadikan pembanding tambahan sesuai tujuan. |
| Hanya ingin mempertahankan baseline TA 1 sebagai acuan? | Baseline ResNet-50 dapat digunakan sebagai acuan setelah protokolnya diperiksa. Keunggulan terhadap baseline ini tidak mengukur manfaat SimCLR pada DenseNet atau EfficientNet secara terpisah. |

Untuk perbandingan yang paling lengkap, jalankan baseline ImageNet satu kali untuk setiap backbone. Jika sumber daya terbatas dan TA 2 hanya membandingkan backbone dengan SimCLR, prioritaskan tiga eksperimen SimCLR dengan strategi yang sama. Jalankan baseline ResNet-50 jika acuan TA 1 diperlukan.

Perbandingan SimCLR dan ImageNet juga melibatkan perbedaan sumber data dan proses pre-training. Catat perbedaan itu saat menafsirkan hasil.

## 4. Urutan menjalankan

Buka PowerShell. Tetapkan lokasi dan masuk ke folder yang akan dijalankan.

```powershell
$Root = 'C:\TA\malhari + anno'
$Code = Join-Path $Root 'kodings'
Set-Location (Join-Path $Code 'resnet50')
python smoke_test.py
```

Smoke test memeriksa model tanpa dataset dan tanpa mengunduh bobot. Ulangi di folder lain bila diperlukan.

### Persiapan patch sekali

Pastikan patch berasal dari development set yang sama. Jika belum ada patch yang sesuai, jalankan

```powershell
Set-Location (Join-Path $Code 'resnet50')
python preprocess.py
```

Patch dipakai bersama. Gunakan folder patch baru yang kosong jika pembagian data berubah. Ekstraksi tidak membersihkan patch lama secara otomatis.

### ResNet-50

```powershell
Set-Location (Join-Path $Code 'resnet50')
python smoke_test.py
python train.py
python evaluation.py
python finetune_train.py frozen
python finetune_train.py partial
python finetune_train.py full
python finetune_train.py baseline
```

### DenseNet-121

```powershell
Set-Location (Join-Path $Code 'densenet121')
python smoke_test.py
python train.py
python evaluation.py
python finetune_train.py frozen
python finetune_train.py partial
python finetune_train.py full
python finetune_train.py baseline
```

### EfficientNet-B0

```powershell
Set-Location (Join-Path $Code 'efficientnet_b0')
python smoke_test.py
python train.py
python evaluation.py
python finetune_train.py frozen
python finetune_train.py partial
python finetune_train.py full
python finetune_train.py baseline
```

Perintah di atas menjalankan seluruh ablasi dan baseline. Jika strategi TA 2 sudah ditetapkan sebagai FT-C, perintah `frozen` dan `partial` dapat dilewati. `evaluation.py` menjalankan evaluasi KNN dan dapat dilewati jika KNN tidak masuk rancangan TA 2. Jangan menjalankan ulang perintah training yang sudah selesai tanpa memeriksa hasil dan checkpoint.

`train.py` melakukan pre-training SimCLR. `finetune_train.py` dengan `frozen`, `partial`, atau `full` memuat checkpoint SimCLR terbaik yang tersedia di folder backbone itu. Perintah `baseline` memulai dari ImageNet secara mandiri. Bobot ImageNet membutuhkan unduhan atau cache lokal.

Jika terjadi error, periksa pesan terakhir dan lokasi aktif sebelum melanjutkan. Setiap perintah dijalankan dari folder metode masing-masing.

## 5. Grad-CAM dan rekap

Setelah fine-tuning, jalankan Grad-CAM untuk strategi yang sudah ditentukan melalui validasi. Contoh untuk FT-C di ResNet-50

```powershell
Set-Location (Join-Path $Code 'resnet50')
python gradcam.py full
```

Ganti `full` dengan `frozen`, `partial`, atau `baseline` sesuai checkpoint yang tersedia. Jalankan dari folder lain untuk backbone lain.

Setelah laporan strategi yang sama tersedia di ketiga backbone, jalankan dari salah satu folder metode

```powershell
python bandingkan_backbone.py --strategy full
python bandingkan_backbone.py --strategy baseline
```

Perintah kedua memerlukan ketiga baseline. Pilihan strategi lain ialah `frozen` dan `partial`. CSV tersimpan sebagai `runs_ta2\comparison_<strategy>.csv`.

Perintah tambahan di setiap folder metode

```powershell
python compare_models.py
python knn_table.py
python gradcam_compare.py full
```

`gradcam_compare.py` membutuhkan baseline dan checkpoint strategi yang dipilih pada backbone yang sama.

## 6. Lokasi hasil dan checkpoint

Contoh hasil ResNet-50 di bawah `C:\TA\malhari + anno`

```text
runs_ta2\resnet50\
├── checkpoints_simclr\          # Checkpoint encoder dan log TensorBoard
├── hasil_knn_simclr\             # Laporan KNN
├── hasil_finetune_simclr\        # Checkpoint, report, confusion matrix, Grad-CAM
├── 4_3_knn\
├── 4_5_comparison\
└── 4_6_gradcam\
```

DenseNet dan EfficientNet memakai subfolder masing-masing. `train.py` melanjutkan `latestcheck.pth` jika ditemukan. Untuk eksperimen baru, gunakan folder hasil yang bersih atau arsipkan hasil lama terlebih dahulu.

Folder baru tidak otomatis mengambil checkpoint TA 1. Bobot encoder mentah ResNet-50 lama yang sesuai dapat dimuat oleh pemuat baru. Jika memakai ulang, pastikan split dan protokolnya sama, lalu tempatkan hanya checkpoint encoder terbaik yang dipilih pada `runs_ta2\resnet50\checkpoints_simclr` dengan nama `simclr_best_epoch_N.pth`. Pemilihan otomatis memakai nomor epoch terbesar dari file yang cocok. Jangan mencampur checkpoint dari run berbeda.

Checkpoint lengkap `latestcheck.pth` TA 1 memakai nama parameter internal lama dan tidak didukung untuk resume langsung. Checkpoint fine-tuning ResNet-50 lama yang sesuai dapat dipakai untuk Grad-CAM melalui `--checkpoint`.

## 7. Pemeriksaan sebelum membandingkan

- Gunakan split, label, preprocessing, seed, metrik, dan aturan pemilihan checkpoint yang sama.
- Pilih strategi atau checkpoint menggunakan validasi. Kode saat ini menghitung metrik test setelah setiap strategi selesai. Jangan gunakan hasil test untuk mengubah pilihan atau menyetel model.
- Kode memilih checkpoint fine-tuning berdasarkan validation ROC-AUC, dengan accuracy sebagai cadangan jika AUC tidak tersedia. Checkpoint terbaik bisa berasal dari warm-up; periksa Best Epoch pada laporan.
- Pembagian fine-tuning bersifat stratified pada tingkat citra. Pemisahan pasien memerlukan ID pasien. Pastikan pasien atau citra yang sama tidak tersebar antar-development dan test.
- SimCLR menggunakan patch development sebelum pembagian fine-tuning. Validasi fine-tuning dapat berisi citra yang sudah dilihat secara tanpa label saat pre-training. Catat hal ini dalam metode dan keterbatasan evaluasi.
- Kesamaan rancangan ResNet-50 dengan TA 1 tidak menjamin angka hasil identik. Perangkat, versi pustaka, seed, urutan data, dan checkpoint dapat memengaruhi hasil. Paket baru menggunakan satu GPU untuk pre-training. Untuk perbandingan terkontrol, gunakan protokol yang sama pada ketiga backbone.

