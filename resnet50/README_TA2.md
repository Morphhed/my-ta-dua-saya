# TA 2 — Perbandingan backbone SimCLR + CBAM

Ketiga folder memakai kode yang sama. Satu-satunya perbedaan ialah nilai ARCH di backbone.py. Kode ini disiapkan dari versi utama yang diberikan. Model baru menyimpan bobot encoder mentah dan checkpoint fine-tuning dengan struktur backbone.net. Checkpoint ResNet lama yang sesuai dapat dimuat untuk evaluasi Grad-CAM melalui --checkpoint. Simpan hasil TA 1 di tempat semula.

## Persiapan

1. Ekstrak ketiga folder. Gunakan satu environment Python yang memuat PyTorch dan torchvision yang kompatibel. Untuk GPU, ikuti pemasangan resmi PyTorch sesuai CUDA. Dependensi lain tercantum di requirements.txt.
2. Atur EXTERNAL_DRIVE di config.py. Folder train harus berisi development dan test berisi test independen yang sudah ditetapkan. Terapkan pengaturan path yang sama pada ketiga folder.
3. Pastikan pembagian sumber identik untuk ketiga backbone. Preprocessing membaca train secara rekursif. Pastikan tidak ada citra test di train dan gunakan folder patch yang bersih dari eksperimen dengan split berbeda. Nama sumber harus unik. Kode ini tidak menjamin pemisahan tingkat pasien.
4. Jalankan python smoke_test.py di setiap folder untuk memeriksa bentuk fitur, kelompok parameter, checkpoint, dan gradien Grad-CAM tanpa mengunduh bobot.

## Menjalankan

Jalankan perintah dari dalam masing-masing folder.

    python preprocess.py
    python train.py
    python evaluation.py
    python finetune_train.py frozen
    python finetune_train.py partial
    python finetune_train.py full
    python finetune_train.py baseline
    python gradcam.py full

Patch sama untuk semua backbone. Jalankan preprocess sekali apabila ketiganya menggunakan EXTERNAL_DRIVE dan PATCH_DATA_DIR yang sama serta split tidak berubah. Jika patch lama dibuat dari split berbeda, gunakan direktori patch baru yang kosong.

Baseline menggunakan bobot ImageNet dari torchvision dan memerlukan akses unduhan atau cache. SimCLR dimulai dari bobot acak. Batch SimCLR dan learning rate dipertahankan dari kode awal. Sesuaikan kemampuan GPU dengan hati-hati dan catat perubahan pada semua eksperimen. Jika batch diubah, jumlah pasangan negatif SimCLR juga berubah.

Opsional

    python compare_models.py
    python knn_table.py
    python gradcam_compare.py full
    python bandingkan_backbone.py --strategy full

Jalankan bandingkan_backbone.py setelah ketiga report strategi yang dipilih tersedia. Hasil CSV disimpan pada runs_ta2. Gunakan --runs "lokasi/runs_ta2" untuk lokasi lain.

## Strategi

Semua backbone diikuti satu CBAM, global average pooling, dan FC biner. Proyeksi SimCLR memakai ukuran fitur encoder masing-masing ke 512, 512, lalu 128.

| Backbone | Fitur | Bagian awal | Bagian tengah | Bagian akhir untuk FT-B |
| --- | ---: | --- | --- | --- |
| ResNet-50 | 2048 | stem, layer1–2 | layer3 | layer4 |
| DenseNet-121 | 1024 | stem, denseblock1–2 dan transition1–2 | denseblock3, transition3 | denseblock4, norm5 |
| EfficientNet-B0 | 1280 | features[0:4] | features[4:7] | features[7:9] |

FT-A melatih CBAM dan FC. FT-B melatih bagian akhir, CBAM, dan FC. FT-C melatih semua bagian. Strategi partial dipetakan ke bagian akhir setiap arsitektur dan tidak menyamakan jumlah parameter. Alias layer4 masih diterima pada finetune_train.py, tetapi gunakan partial agar berlaku untuk ketiganya.

Warm-up CBAM dan FC berlangsung 5 epoch. Pada warm-up, FT-A, dan FT-B, statistik BatchNorm backbone dibekukan. Parameter BatchNorm pada bagian akhir FT-B tetap dapat dilatih. Pada FT-C dan fase kedua baseline, BatchNorm mengikuti mode training. Bagian backbone yang dibekukan juga dijalankan dalam mode evaluasi.

Checkpoint dan hasil dipisahkan ke EXTERNAL_DRIVE/runs_ta2/<arch>. Patch dibagikan. Hindari melanjutkan eksperimen baru di folder hasil lama tanpa memeriksa checkpoint dan konfigurasi. train.py melanjutkan latestcheck.pth jika ada.

## Evaluasi

Gunakan split, metrik, seed, dan aturan pemilihan checkpoint yang sama. Pilih checkpoint dan strategi berdasarkan validation set. Hasil test dilaporkan setelah pilihan ditetapkan. Kode awal mengevaluasi test untuk setiap strategi, sehingga hasil test tidak boleh dipakai untuk mengubah pemilihan model. Untuk klaim tingkat pasien diperlukan identitas pasien dan pembagian berdasarkan pasien.

## Keterbatasan

Pengelompokan blok merupakan rancangan untuk perbandingan TA 2. Kinerja nyata perlu diperoleh dari training. Ukuran batch 128 dan resolusi 224 mengikuti kode sumber. Periksa penggunaan GPU sebelum menjalankan seluruh eksperimen.
