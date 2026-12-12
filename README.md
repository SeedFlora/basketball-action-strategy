# Mengenali aksi basket dan membaca strategi pertandingan

**Bisakah komputer membedakan dribble, layup, dan shoot dari 17 titik tubuh?** Lalu, saat menelaah pertandingan, situasi tembakan dan pertahanan mana yang menarik untuk dilatih? Proyek ini mengajak pembaca menjawab dua pertanyaan itu dengan Python, PyTorch, dan scikit-learn. Semua eksperimen utama bisa dijalankan di CPU.

[Mulai praktik](#mulai-praktik) · [Hasil pengujian](#hasil-pengujian) · [Arsitektur](#arsitektur-gatedmotionnet) · [Strategi pertandingan](#strategi-pertandingan) · [Latihan mandiri](#latihan-mandiri) · [Rujukan](#rujukan)

| Jika ingin … | Mulai di sini | Temuan utama |
| --- | --- | --- |
| Melihat contoh analisis lengkap | [Laporan latihan dan laga](hasil/laporan-hybrid.md) | Dua sumber dipertemukan melalui kategori aksi. |
| Memilih model untuk sampel kecil | [MiniRocket + Ridge](hasil/rocket/metrics.json) | 28 dari 30 klip benar, macro-F1 0,933. |
| Mempelajari rancangan jaringan baru | [GatedMotionNet](eksperimen/model.py) dan [uji komponennya](hasil/ablation/comparison.json) | Macro-F1 0,764 dibanding 0,721 untuk CNN temporal. |
| Mencoba gabungan ML dan DL | [Fusi fitur](eksperimen/fusi.py) dan [hasilnya](hasil/fusi/metrics.json) | Macro-F1 0,847. MiniRocket sendiri masih unggul. |
| Menelaah tembakan | [Model pertandingan](hasil/skillcorner/metrics.json) | Random forest meraih ROC-AUC 0,643 pada 10 laga. |

> **Status penelitian** — Uji awal pada 60 klip HAA4D, dengan hanya 24 contoh latih. Angka aksi di tabel merupakan rata-rata lima seed CPU pada 30 klip uji yang sama. Belum ada bukti bahwa rancangan ini mencapai *state of the art* (SOTA) atau berlaku pada pemain baru. Seluruh kode, hasil positif, dan hasil yang melemahkan hipotesis tersedia untuk diperiksa.

## Peta belajar

| Tahap | Praktik | Tanda sudah paham |
| --- | --- | --- |
| 1. Membaca data | Cetak ukuran satu klip sebelum dan setelah normalisasi. | Bisa menjelaskan mengapa 17 sendi menghasilkan 51 kanal. |
| 2. Melatih CNN | Latih model dasar lalu buka matriks kesalahan. | Bisa menunjukkan kelas mana yang tertukar. |
| 3. Membaca jaringan | Telusuri `motion_signals`, `motion_weight`, dan `encode`. | Bisa menghitung bobot gerakan ketika satu sendi hilang. |
| 4. Menguji hipotesis | Bandingkan lima varian pada pembagian yang sama. | Bisa menjelaskan mengapa mengambil seed tertinggi menyesatkan. |
| 5. Menggabungkan fitur | Jalankan MiniRocket dan fusi dengan Ridge. | Bisa memisahkan efek penambahan fitur dari efek skala. |
| 6. Membaca pertandingan | Bandingkan probabilitas tembakan dan tabel screen. | Bisa membedakan kualitas prediksi, pola permainan, dan efek sebab-akibat. |

```mermaid
flowchart TD
    A["HAA4D · 60 klip skeleton 2D"] --> B["Normalisasi · 51 kanal × 32 langkah"]
    B --> C["CNN dan GatedMotionNet"]
    B --> D["MiniRocket dan Ridge"]
    C --> E["Fusi representasi"]
    D --> E
    C --> F["Evaluasi per klip"]
    D --> F
    E --> F
    G["SkillCorner · 10 pertandingan ACB"] --> H["Probabilitas tembakan per laga uji"]
    G --> I["Ringkasan peluang setelah screen"]
    F --> J["Laporan menurut kategori aksi"]
    H --> J
    I --> J
```

**Dua jenis penggabungan perlu dibedakan.** Fusi model menggunakan dua representasi dari *klip yang sama*. Laporan pertandingan mengaitkan dua dataset melalui arti aksi. HAA4D dan SkillCorner tidak menyediakan pasangan pemain, waktu, atau kejadian yang dapat diverifikasi. Menggabungkan baris keduanya secara acak akan mengarang hubungan. Karena itu, hanya fitur ACB yang masuk ke model keberhasilan tembakan.

## Mulai praktik

### 1. Siapkan lingkungan

Contoh memakai PowerShell di Windows, Git, dan Python 64-bit. Jalankan dari satu jendela agar variabel lingkungan tetap aktif. Gunakan direktori lain yang kosong bila sudah ada salinan proyek. Jika sudah berada di folder proyek, langsung mulai dari baris `$env:PIP_CACHE_DIR`.

```powershell
New-Item -ItemType Directory -Force -Path D:\research | Out-Null
Set-Location D:\research
git clone https://github.com/SeedFlora/basketball-action-strategy.git
Set-Location basketball-action-strategy

$env:PIP_CACHE_DIR = "$PWD\.cache\pip"
$env:NUMBA_CACHE_DIR = "$PWD\.cache\numba"
$env:TEMP = "$PWD\.cache\tmp"
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
python --version
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
```

Pilih **satu** instalasi PyTorch. Untuk CPU, jalankan perintah berikut.

```powershell
& $py -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

Untuk GPU NVIDIA dengan driver yang mendukung CUDA 12.8, pilihan yang dipakai pada uji GPU adalah berikut. Jika konfigurasi perangkat berbeda, cocokkan paket dengan [panduan PyTorch](https://pytorch.org/get-started/locally/).

```powershell
& $py -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Lanjutkan dengan paket penelitian. `requirements-rocket.txt` sudah menyertakan `requirements.txt`. Untuk belajar CNN dan analisis pertandingan saja, cukup instal `requirements.txt`.

```powershell
& $py -m pip install -r requirements-rocket.txt
& $py -m pip check
& $py -c "import torch; print(torch.__version__, 'CUDA', torch.cuda.is_available())"
& $py -m unittest discover -s tests -v
```

Delapan tes berjalan tanpa dataset mentah. [Tes kode](tests/test_audit.py) memeriksa sinyal gerak, batas gerbang, panjang klip, pembagian subjek, dan kriteria tembakan. [Tes angka](tests/test_hasil.py) menghitung ulang skor dari 45 matriks kesalahan, mencocokkan percobaan mandiri, dan memeriksa pemisahan laga.

**Lingkungan saat hasil dibuat** menggunakan Python 3.13.5, NumPy 2.4.6, pandas 2.3.3, SciPy 1.17.1, scikit-learn 1.9.0, PyTorch 2.11.0+cu128, sktime 1.3.0, dan Numba 0.66.0. Berkas dependensi mengizinkan rentang versi untuk beberapa pustaka. Untuk mendekati versi acuan, jalankan juga perintah ini setelah instalasi.

```powershell
& $py -m pip install numpy==2.4.6 pandas==2.3.3 scipy==1.17.1 scikit-learn==1.9.0
& $py -m pip check
```

### 2. Dari data ke laporan

Unduhan HAA4D sekitar 34 MB berisi skeleton 2D kelas utama. Kode membaca langsung berkas ZIP. Data laga memerlukan sekitar 34 MB lagi. Tidak diperlukan video mentah, ekstraksi pose, atau pengunduhan bobot jaringan. Semua perintah berikut menyimpan hasil baru di `ulang/` agar hasil acuan `hasil/` tetap utuh.

```powershell
& $py eksperimen/unduh.py
$zip = "data/haa4d_primary_2d.zip"
& $py eksperimen/skeleton.py --dataset haa4d --data $zip --device cpu --model cnn --output ulang/cnn
& $py eksperimen/skeleton.py --dataset haa4d --data $zip --device cpu --model hybrid --output ulang/hybrid
& $py eksperimen/strategy.py --download --output ulang/skillcorner
& $py eksperimen/integrasi.py --skeleton ulang/hybrid/metrics.json --strategy ulang/skillcorner/metrics.json --output ulang/laporan-hybrid.md
Get-Content -Encoding UTF8 ulang/laporan-hybrid.md
```

Untuk membandingkan semua model dan mencoba fusi, lanjutkan di jendela yang sama.

```powershell
& $py eksperimen/bandingkan.py --dataset haa4d --data $zip --device cpu --seeds 42 43 44 45 46 --output ulang/ablation
& $py eksperimen/rocket.py --data $zip --output ulang/rocket
& $py eksperimen/fusi.py --data $zip --output ulang/fusi
& $py eksperimen/integrasi.py --skeleton ulang/hybrid/metrics.json --strategy ulang/skillcorner/metrics.json --output ulang/laporan-hybrid.md
```

`bandingkan.py` menjalankan 5 varian × 5 seed. `fusi.py` melatih kembali jaringan dan transformasi MiniRocket untuk tiap seed. Saat pertama dijalankan, Numba perlu mengompilasi beberapa fungsi. Tunggu hingga program selesai sebelum membaca JSON.

| Keluaran di `ulang/` | Cara memakainya |
| --- | --- |
| `cnn/metrics.json` dan `hybrid/metrics.json` | Periksa `model.best_epoch`, `test.per_class`, dan `test.confusion_matrix`. Masing-masing berasal dari satu pelatihan. |
| `hybrid/weights.pt` | Bobot terbaik dan metadata untuk inferensi lokal. |
| `ablation/comparison.json` | Lihat `models.hybrid.runs` untuk nilai setiap seed, termasuk uji titik hilang. |
| `rocket/metrics.json` dan `fusi/metrics.json` | Bandingkan model mentah, perubahan skala, dan gabungan fitur. |
| `skillcorner/metrics.json` | Periksa fitur, ID laga per fold, dan metrik gabungan. |
| `skillcorner/predictions.csv` dan `skillcorner/team_scores.csv` | Audit prediksi tembakan serta kecocokan skor akhir per tim. |
| `skillcorner/screen_chances.csv` dan `skillcorner/screens.csv` | Telusuri peluang sebelum membaca ringkasan pertahanan. |
| `laporan-hybrid.md` | Baca indikator latihan dan laga berdampingan. |

Jika hanya mencoba satu perintah lebih dahulu, gunakan `& $py eksperimen/unduh.py`. [Pengunduh](eksperimen/unduh.py) memeriksa SHA-256 pada unduhan pertama dan pada arsip yang sudah ada. Hash acuan adalah `a63801fd7eb0a6eed1780b65549bcee413956394e686b79b1602c9139742f8ff`. Data pertandingan diambil dari [versi SkillCorner yang dipakai](https://github.com/SkillCorner/opendata-basketball/tree/4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66). Opsi `--download` mengisi berkas yang belum ada. Gunakan `--data data/acb-baru` saat ingin mengunduh ke direktori kosong.

## Dari koordinat ke contoh latih

1. Pilih hanya `basketball_dribble`, `basketball_layup`, dan `basketball_shoot`. Setiap berkas berisi satu klip dengan bentuk `[T, 17, 2]`. Nilai `T` berbeda antarklip.
2. Tandai observasi dengan kedua koordinat terhingga dan pasangan koordinat selain `(0, 0)`. Simpan indikator biner `m`. Indikator ini menyatakan ketersediaan titik. Ia tidak mengukur keyakinan pelacak.
3. Geser titik ke pusat panggul per frame menggunakan indeks 1 dan 4 pada tata letak HAA4D. Saat keduanya tidak lengkap, gunakan median titik yang tampak. Hitung skala dari median diagonal kotak pembatas tubuh sepanjang klip.
4. Interpolasikan koordinat ke 32 langkah. Ambil mask dari frame terdekat. Pada tepi lintasan, interpolasi mempertahankan nilai terdekat yang tersedia. Sendi yang hilang sepanjang klip tetap nol.
5. Susun kanal `(x, y, m)` untuk setiap sendi. Satu klip menjadi matriks `[51, 32]`. Satu batch berisi delapan klip memiliki bentuk `[8, 51, 32]`.

**Coba lihat sendiri.** Jalankan blok PowerShell berikut dari akar proyek.

```powershell
@'
from pathlib import Path
from collections import Counter
from eksperimen.skeleton import load_haa4d, make_splits, CLASSES

clips, excluded = load_haa4d(Path("data/haa4d_primary_2d.zip"), 32)
print("Jumlah per kelas", Counter(CLASSES[c.label] for c in clips))
print("Contoh", clips[0].clip_id, clips[0].features.shape)
print("Sendi pertama, lima langkah awal")
print(clips[0].features[:3, :5])
print("Latih / validasi / uji", [len(part) for part in make_splits(clips, "haa4d", 42)])
'@ | & $py -
```

### Audit dan pembagian data

Audit arsip acuan menemukan 3.522 frame dan 59.874 pasangan koordinat pada 60 klip. Semua titik memenuhi aturan validitas di atas. Tidak ditemukan klip mentah identik atau frame identik antarklip dalam sampel. Dua rekaman pemain yang sama masih bisa memiliki koordinat berbeda.

| Partisi | Indeks dalam setiap kelas | Per kelas | Jumlah | Fungsi |
| --- | --- | ---: | ---: | --- |
| Latih | 000–007 | 8 | 24 | Menaksir bobot, parameter transformasi, dan statistik standardisasi |
| Validasi | 008–009 | 2 | 6 | Memilih epoch jaringan |
| Uji | 010–019 | 10 | 30 | Mengukur kinerja dan menguji gangguan |

Pembagian mengikuti indeks [protokol HAA4D](https://cse.hkust.edu.hk/haa4d/dataset.html). Satu klip menghasilkan satu contoh sehingga potongan dari klip yang sama tidak menyebar ke partisi lain. Indeks tidak menjamin pemisahan pemain. Hasil juga hanya berlaku untuk tugas tiga kelas di sini. Skor dari evaluasi seluruh kelas HAA4D atau dataset lain memerlukan protokol pembanding tersendiri.

## Arsitektur GatedMotionNet

**Hipotesis** — Posisi sendi memberi informasi tentang postur saat melepaskan bola. Gerak berulang dapat membantu mengenali dribble. Ketika banyak pasangan titik tidak teramati, kontribusi cabang gerak sebaiknya dibatasi. Jaringan mempelajari campuran kedua sinyal untuk tiap kanal dan langkah waktu.

Gagasan dua cabang mengacu pada [HCN](https://www.ijcai.org/proceedings/2018/109). Pembagian waktu dekat dan berjeda terinspirasi oleh [SkateFormer](https://arxiv.org/abs/2403.09508). Implementasi ini hanya mempartisi waktu setelah konvolusi. SkateFormer asli juga memodelkan hubungan antarsendi. Baca [kode jaringan](eksperimen/model.py) dari fungsi `motion_signals` sampai `forward`.

**Kontribusi yang diuji** adalah aturan penggabungan pose dan perpindahan yang memanfaatkan cakupan pasangan titik, besar perpindahan, dan sinyal pembalikan arah yang dibobot amplitudo. Bobot gerak dibatasi secara eksplisit oleh cakupan. Sesudah penggabungan, satu modul perhatian berbagi bobot antara dua pola waktu. Kebaruan universal kombinasi tersebut belum diverifikasi.

![GatedMotionNet menggabungkan pose dan gerak dari 17 sendi melalui gerbang adaptif, atensi temporal, dan klasifikasi tiga aksi basket.](gambar/GatedMotionNet.png)

[Sumber draw.io dua halaman](gambar/Arsitektur-Model.drawio) · [SVG yang dapat diedit](gambar/GatedMotionNet.svg) · [PNG resolusi tinggi](gambar/GatedMotionNet.png)

Baca alur dari atas ke bawah. Ukuran fitur ditulis dalam urutan kanal × waktu untuk satu klip. Encoder pose dan encoder gerak memiliki bobot konvolusi terpisah. Kotak bergaris putus-putus mengatur kontribusi gerak. Pada kedua kisi atensi, sel hitam menunjukkan contoh kelompok waktu yang diproses bersama.

**Untuk menyunting gambar**, unduh berkas draw.io dan buka melalui menu File → Open From → Device di diagrams.net. Pilih tab GatedMotionNet atau Fusi MiniRocket. Klik dua kali label yang ingin diubah. Kotak dan konektor juga dapat dipindahkan. Simpan sumber draw.io, lalu ekspor SVG dengan opsi *Include a copy of my diagram* agar data diagram dapat dibuka kembali. Versi SVG di sini juga memuat objek vektor dan teks yang dapat disunting di Inkscape.

### Menghitung gerbang dengan tangan

Untuk satu sendi pada waktu `t`, tulis posisi ternormalisasi sebagai `p[t]` dan mask sebagai `m[t]`. Awal klip memakai perpindahan nol.

```text
q[t] = m[t] × m[t-1]
d[t] = q[t] × (p[t] - p[t-1])
s[t] = panjang vektor d[t]
r[t] = min(s[t], s[t-1]) × max(0, -cosinus(d[t], d[t-1]))
```

Misalkan koordinat x bergerak dari 0 ke 2 lalu ke 1, sementara y konstan. Dua perpindahan terakhir bernilai +2 dan −1. Arahnya berlawanan sehingga cosinus bernilai −1 dan `r` bernilai 1. Jika observasi tengah hilang, kedua pasangan tidak sah dan kontribusi pembalikan menjadi nol. Ini menghindari lonjakan akibat membandingkan koordinat yang terisi dengan titik hilang.

Untuk seluruh sendi pada satu langkah, `c` adalah proporsi pasangan valid. Jumlah `s` dan `r` masing-masing dibagi jumlah pasangan valid dengan penyebut minimum satu. Konvolusi kecil mengolah tiga sinyal itu menjadi 48 bobot.

```text
w = c × sigmoid(Conv1D(GELU(Conv1D([c, rerata_s, rerata_r]))))
z = (1 - w) × fitur_pose + w × fitur_gerak
```

Jika hanya 11 dari 17 pasangan tersedia, bobot gerak maksimum sekitar 0,647. Jika tidak ada pasangan, `w = 0`. Cakupan penuh membuat model bebas memilih campuran. Karena panjang klip dinormalisasi, besar perpindahan di sini dihitung per langkah hasil sampling. Kecepatan dalam meter per detik tidak tersedia.

### Melacak ukuran tensor

| Tahapan untuk batch 8 | Bentuk keluaran | Detail |
| --- | --- | --- |
| Dua cabang | masing-masing `[8, 48, 32]` | Conv1D kernel 3, BatchNorm, GELU |
| Gerbang | `[8, 48, 32]` | 3 → 12 → 48 kanal, kernel 3 kemudian 1 |
| Campuran, max pooling, konvolusi | `[8, 48, 16]` | MaxPool lebar 2, Conv1D kernel 3, BatchNorm, GELU |
| Perhatian | `[8, 48, 16]` | LayerNorm, 4 kepala, konteks dirata-ratakan lalu ditambah lewat koneksi residual |
| Ringkasan | `[8, 96]` | Gabungkan rerata waktu dan nilai maksimum tiap kanal |
| Klasifikasi | `[8, 3]` | Dropout 0,2 dan lapisan linear |

Pada urutan 16 token, kelompok lokal pertama berisi `[0, 1, 2, 3]`. Kelompok berjeda pertama berisi `[0, 4, 8, 12]`. Pola kedua menghubungkan posisi yang sama pada beberapa bagian klip. Model tidak memakai anotasi fase biomekanika. Kode `PartitionAttention` juga menangani panjang selain 16.

### Mengapa tetap mencoba MiniRocket?

Dengan 24 klip latih, banyak parameter jaringan harus dipelajari dari sedikit contoh. [MiniRocket](https://doi.org/10.1145/3447548.3467231) menyediakan cara lain untuk mendeskripsikan deret waktu. Berbagai pola konvolusi menghasilkan fitur berupa proporsi respons yang melampaui ambang. [Eksperimen mandiri](eksperimen/rocket.py) memakai `MiniRocketMultivariate`, 9.996 fitur, standardisasi, lalu `RidgeClassifier(alpha=1.0)`. Parameter transformasi dan skala hanya dihitung dari 24 klip latih.

[Percobaan fusi](eksperimen/fusi.py) mengambil 96 fitur dari jaringan pada epoch validasi terbaik. Bobot jaringan dibekukan. Tiap blok distandardisasi menurut data latih dan dibagi akar jumlah kolom latih dengan varians positif. Tujuannya agar blok 9.996 fitur tidak otomatis mendominasi blok 96 fitur karena ukurannya. Kedua blok digabung menjadi **10.092 fitur** sebelum Ridge. Normalisasi ini turut mengubah pengaruh regularisasi. Dua kontrol blok tunggal membantu membedakan pengaruh skala dan pengaruh penambahan informasi.

![Fusi eksploratif menggabungkan 9.996 fitur MiniRocket dan 96 fitur GatedMotionNet sebelum klasifikasi Ridge.](gambar/Fusi-MiniRocket-GatedMotionNet.png)

[Sumber draw.io halaman kedua](gambar/Arsitektur-Model.drawio) · [SVG yang dapat diedit](gambar/Fusi-MiniRocket-GatedMotionNet.svg) · [PNG resolusi tinggi](gambar/Fusi-MiniRocket-GatedMotionNet.png)

## Hasil pengujian

### Protokol yang sama untuk setiap varian

- Setiap jaringan dilatih 30 epoch dengan batch 8, AdamW, laju belajar 0,001, dan weight decay 0,01. Bobot *cross-entropy* berbanding terbalik dengan frekuensi kelas latih. Pada HAA4D ketiga bobot sama.
- Epoch pertama dengan macro-F1 validasi tertinggi dipakai untuk evaluasi. Enam klip validasi membuat keputusan ini peka terhadap satu perubahan prediksi.
- Seed 42, 43, 44, 45, dan 46 mengatur keacakan pelatihan. Generator pengacakan DataLoader terpisah dari inisialisasi model sehingga urutan batch pada seed yang sama dapat dibandingkan.
- Akurasi adalah proporsi prediksi benar. F1 per kelas adalah `2 TP / (2 TP + FP + FN)`. Macro-F1 merata-ratakan F1 tiap kelas dengan bobot yang sama. Model yang selalu menjawab satu kelas memperoleh macro-F1 0,1667.
- Tabel menampilkan rerata ± simpangan baku sampel antarseed. **Jumlah klip uji tetap 30.** Lima pengulangan mengukur variasi pelatihan pada data yang sama. Interval kepercayaan untuk populasi pemain memerlukan rancangan sampling lain.

### Uji komponen jaringan

| Varian | Perubahan | Parameter | Macro-F1 | Akurasi | Macro-F1 titik hilang |
| --- | --- | ---: | ---: | ---: | ---: |
| `cnn` | Satu cabang TemporalCNN | 29.379 | 0,7205 ± 0,1335 | 0,7200 | **0,5898 ± 0,1050** |
| `fixed` | Dua cabang, bobot tetap `c/2` | 31.683 | 0,7222 ± 0,1524 | 0,7467 | 0,5330 ± 0,1366 |
| `no_turn` | Sinyal pembalikan diisi nol | 32.427 | 0,7380 ± 0,1042 | 0,7600 | 0,4786 ± 0,0945 |
| `no_attention` | Modul perhatian dilepas | 22.923 | 0,7452 ± 0,1233 | 0,7667 | 0,4588 ± 0,1350 |
| `hybrid` | GatedMotionNet lengkap | 32.427 | **0,7638 ± 0,1342** | **0,7867** | 0,5204 ± 0,0748 |

[Seluruh percobaan, simpangan baku akurasi, dan matriks kesalahan](hasil/ablation/comparison.json) tersedia untuk audit. Rerata model lengkap lebih tinggi 0,0434 daripada CNN. Sinyal pembalikan memberi selisih 0,0258 terhadap `no_turn` dan perhatian memberi selisih 0,0187 terhadap `no_attention`. Selisih dihitung sebelum pembulatan. Variasi antarseed cukup besar. Melepas perhatian juga mengurangi jumlah parameter sehingga kontribusi kapasitas model belum terpisah.

| Seed CPU | 42 | 43 | 44 | 45 | 46 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN | 0,4998 | 0,7676 | **0,8611** | 0,7348 | **0,7389** |
| GatedMotionNet | **0,5944** | **0,8997** | 0,6959 | **0,9015** | 0,7277 |

Model lengkap menang pada tiga dari lima seed. Melaporkan 0,9015 saja akan memberi gambaran yang terlalu optimistis.

### Uji titik hilang

Semua titik pada klip acuan tersedia. Untuk melihat dampak gangguan, [skrip perbandingan](eksperimen/bandingkan.py) membuat tiga salinan data uji dengan seed mask 101, 102, dan 103. Untuk setiap klip, enam sendi acak dari 17 dihilangkan sepanjang `floor(T/2)` frame berurutan mulai dari posisi acak. Proses ini terjadi **sebelum** normalisasi dan interpolasi. Pelatihan dan pemilihan epoch tetap memakai klip bersih.

Skor tiga pola dirata-ratakan dahulu per seed model, kemudian diringkas antar-seed. GatedMotionNet turun dari 0,7638 menjadi 0,5204. CNN masih mencapai 0,5898. Hasil ini melemahkan dugaan bahwa pembatas gerak otomatis membuat model lebih tahan ketika titik hilang. Hilangnya panggul juga dapat mengubah pusat acuan. Uji lanjutan dapat membedakan gangguan panggul dari gangguan sendi lain. Pola buatan di sini belum mewakili semua kegagalan pelacakan di lapangan.

### Fusi ML dan DL

| Fitur sebelum Ridge | Macro-F1 | Akurasi | Macro-F1 titik hilang |
| --- | ---: | ---: | ---: |
| MiniRocket standar | **0,9327 ± 0,0000** | **0,9333** | **0,6774 ± 0,0663** |
| MiniRocket dengan pembagian skala blok | 0,8950 ± 0,0000 | 0,9000 | 0,6748 ± 0,0584 |
| Fitur jaringan dengan pembagian skala blok | 0,7844 ± 0,0587 | 0,7867 | 0,4191 ± 0,0676 |
| Gabungan kedua blok | 0,8466 ± 0,0297 | 0,8467 | 0,5030 ± 0,0720 |

**Keputusan untuk sampel ini** — Gunakan MiniRocket standar sebagai acuan terkuat. Menambahkan fitur jaringan pada blok MiniRocket berskala menurunkan rerata dari 0,8950 ke 0,8466. Simpangan nol hanya menunjukkan skor yang sama pada lima percobaan. Matriksnya juga sama, tetapi identitas tiap klip salah tidak disimpan. Lihat [hasil mandiri](hasil/rocket/metrics.json) dan [kontrol fusi](hasil/fusi/metrics.json).

Percobaan fusi muncul setelah hasil uji awal dilihat. Temuan fusi bersifat eksploratif. Untuk menguji ulang hipotesis secara konfirmatori, tetapkan rancangan sebelum membuka data uji baru dan pastikan subjek uji terpisah. Hasil tertinggi di proyek ini belum dapat disetarakan dengan rekor literatur.

### Membaca kesalahan dan melakukan inferensi

Matriks [GatedMotionNet CPU seed 42](hasil/hybrid/metrics.json) memiliki baris kelas asli dan kolom prediksi. Bandingkan dengan [CNN pada seed yang sama](hasil/skeleton-haa4d/metrics.json).

| Asli ↓ / Prediksi → | Dribble | Layup | Shoot |
| --- | ---: | ---: | ---: |
| Dribble | 2 | 8 | 0 |
| Layup | 0 | 8 | 2 |
| Shoot | 0 | 1 | 9 |

Jumlah diagonal memberi `2 + 8 + 9 = 19` prediksi benar dari 30. Kedua klip yang diprediksi dribble memang dribble sehingga precision mencapai 1,00. Model hanya menemukan 2 dari 10 dribble sehingga recall 0,20 dan F1 0,333. Precision yang tinggi dapat muncul bersamaan dengan banyak klip terlewat.

Setelah melatih `hybrid` pada langkah awal, jalankan prediksi untuk satu klip uji. Kolom ke-0, ke-1, dan ke-2 mengikuti urutan `classes` dalam checkpoint. Angka softmax menyatakan bobot relatif ketiga kelas dan belum diuji kalibrasinya.

```powershell
@'
import torch
from pathlib import Path
from eksperimen.model import GatedMotionNet
from eksperimen.skeleton import load_haa4d, make_splits

ckpt = torch.load("ulang/hybrid/weights.pt", map_location="cpu", weights_only=True)
net = GatedMotionNet(ckpt["channels"], len(ckpt["classes"]), ckpt["variant"])
net.load_state_dict(ckpt["state_dict"])
net.eval()
clips, _ = load_haa4d(Path("data/haa4d_primary_2d.zip"), ckpt["frames"])
test = make_splits(clips, "haa4d", 42)[2]
clip = clips[test[0]]
with torch.inference_mode():
    logits = net(torch.from_numpy(clip.features).unsqueeze(0))
    probs = logits.softmax(dim=1)[0]
print("Label", ckpt["classes"][clip.label])
print("Prediksi", ckpt["classes"][probs.argmax().item()])
print(dict(zip(ckpt["classes"], probs.tolist())))
'@ | & $py -
```

### Uji GPU 8 GB

```powershell
& $py eksperimen/skeleton.py --dataset haa4d --data $zip --device cuda --model hybrid --seed 42 --output ulang/hybrid-cuda
(Get-Content -Raw ulang/hybrid-cuda/metrics.json | ConvertFrom-Json).model
```

Pada [uji RTX 3070 Ti Laptop 8 GB](hasil/hybrid-cuda/metrics.json), jaringan lengkap mendapat 21/30 benar, macro-F1 0,6895. PyTorch mencatat puncak alokasi 21.815.296 byte (sekitar 20,8 MiB) dan cadangan allocator 24 MiB. Pemakaian total GPU juga mencakup konteks CUDA, driver, dan proses lain. Pengukuran ini hanya mencakup pelatihan dari koordinat yang sudah tersedia. Ekstraksi pose dari video tidak diuji. Perbedaan aritmetika CPU dan GPU dapat mengubah epoch terpilih. Angka GPU ditampilkan terpisah dari lima seed CPU.

## Strategi pertandingan

Data pertandingan disediakan oleh **[SkillCorner](https://github.com/SkillCorner/opendata-basketball)**. [Analisis ACB](eksperimen/strategy.py) mencakup 10 pertandingan musim 2025–2026. Satu pengamatan model adalah satu percobaan tembakan lapangan atau *field-goal attempt* (FGA).

### Menentukan contoh dan target

- Dari 1.459 kejadian tembakan, 111 tembakan gagal disertai foul dikeluarkan. Tembakan masuk dengan foul tetap dihitung. Hasil akhir mencakup **606 masuk dari 1.348 FGA** atau 44,96%.
- Target `made` bernilai satu jika masuk. Nilai tembakan 2 atau 3 berasal dari atribut percobaan. Lemparan bebas dihitung tersendiri untuk rekonsiliasi skor. Skor hasil rekonstruksi cocok untuk seluruh 20 kombinasi tim dan laga.
- Fitur numerik meliputi `distance`, `closestDefDist`, `shotClock`, `startGameClock`, `period`, `dribblesBefore`, `releaseTime`, dan `attemptedPoints`. Dua fitur kategori ialah `region` dan `shotType`.
- Label hasil, foul, blok, dan nilai kualitas tembakan penyedia tidak dimasukkan sebagai prediktor. Mengingat kriteria FGA dan adanya `releaseTime`, gunakan model untuk menelaah tembakan tercatat secara retrospektif. Keputusan *sebelum* aksi memerlukan fitur yang sudah tersedia pada saat keputusan dibuat.

### Mengapa pembagian harus per pertandingan?

Dua tembakan dari laga yang sama berbagi pemain, lawan, kondisi lapangan, dan konteks skor. `StratifiedGroupKFold` memakai `game_id` sebagai kelompok. Dalam setiap putaran, delapan laga menjadi data latih dan dua laga menjadi data uji. Setiap laga diuji tepat satu kali. Kelima putaran disatukan melalui prediksi *out-of-fold*. Tim atau pemain yang sama masih bisa muncul dalam laga berbeda.

Median untuk nilai numerik kosong, skala regresi logistik, dan kategori *one-hot* dipelajari dalam fold latih. Kategori kosong diberi label `unknown` dan kategori baru ketika pengujian diabaikan encoder. Random forest memakai 200 pohon, kedalaman maksimum 5, dan minimum 12 contoh per daun dengan seed 42.

| Model | ROC-AUC ↑ | Average precision ↑ | Brier ↓ |
| --- | ---: | ---: | ---: |
| Frekuensi masuk data latih | 0,486 | 0,441 | 0,248 |
| Regresi logistik | 0,631 | 0,615 | 0,234 |
| Random forest | **0,643** | **0,635** | **0,227** |

- **ROC-AUC** mengukur kemampuan mengurutkan tembakan masuk di atas yang gagal. Nilai 0,643 tidak dapat dibaca sebagai akurasi 64,3%.
- **Average precision** merangkum precision pada berbagai tingkat recall. Nilainya bergantung pada proporsi tembakan masuk.
- **Brier** merata-ratakan kuadrat selisih probabilitas prediksi dan label biner. Lebih kecil lebih baik. Metrik ini sendiri belum membuktikan kalibrasi.
- Frekuensi dasar sedikit berbeda antarfold karena komposisi laga latih. Setelah prediksi digabung, ROC-AUC pembanding konstan per fold bisa sedikit berbeda dari 0,5.

### Dari probabilitas ke bahan evaluasi latihan

Poin estimasi per percobaan diperoleh dengan mengalikan probabilitas masuk dengan nilai tembakan. Sebagai ilustrasi, probabilitas 0,55 untuk layup dua poin memberi 1,10 poin estimasi. Tembakan tiga poin dengan probabilitas 0,36 memberi 1,08. Selisih 0,02 saja belum cukup untuk memilih opsi karena risiko turnover, rebound, dan peluang foul belum masuk dalam estimasi.

Dalam sampel ACB, 306 dari 494 layup masuk. Rerata layup mencapai 1,239 poin aktual dan 1,216 poin estimasi. Untuk seluruh FGA, reratanya 1,031 poin aktual dan 1,034 poin estimasi. Penyebut, tipe aksi, dan jarak tembakan perlu dilihat sebelum membandingkan pemain atau rancangan latihan.

### Membaca pertahanan saat screen

Dari 1.520 kejadian screen, dipilih screen pertama yang memenuhi syarat untuk setiap peluang serangan yang dapat digunakan. Terdapat 1.051 peluang unik. Screen harus terjadi dalam rentang frame peluang dan melibatkan tim penyerang yang sesuai. Poin dan turnover ditautkan melalui `chanceId` serta tim yang sama sejak frame screen. Lemparan bebas terkait dapat terjadi setelah frame akhir peluang.

| Cara bek pembawa bola menghadapi screen | Peluang | Laga | Poin penyerang per peluang | Turnover |
| --- | ---: | ---: | ---: | ---: |
| Over | 696 | 10 | 0,892 | 11,6% |
| Under | 220 | 10 | 0,859 | 10,5% |
| Switch | 122 | 10 | 0,738 | 13,9% |
| Ice | 9 | 5 | 1,444 | 11,1% |
| Blitz | 4 | 3 | 0,500 | 0,0% |

[Ringkasan CSV](hasil/skillcorner/screens.csv) menampilkan hasil dari sisi penyerang. Contoh pertanyaan untuk pelatih adalah mengapa peluang melawan *switch* menghasilkan 0,738 poin dibanding 0,892 saat *over*. Coba kelompokkan lagi menurut lawan dan waktu tersisa, lalu tonton ulang contoh yang relevan jika memiliki rekamannya. Pilihan pertahanan dipengaruhi situasi dan kemampuan pemain. Angka ini tidak membuktikan bahwa memerintahkan *switch* akan menurunkan poin lawan. Empat peluang *blitz* terlalu sedikit untuk menentukan peringkat pertahanan.

## Menghubungkan latihan dan pertandingan

[Pembuat laporan](eksperimen/integrasi.py) membaca dua JSON secara terpisah. Gunakan contoh berikut untuk memahami penyebut yang berbeda.

| Kategori | Keluaran pengenalan aksi | Konteks pertandingan | Contoh pemakaian |
| --- | --- | --- | --- |
| Dribble | Klip berlabel `dribble` | 13.962 kejadian dribble dan 660 drive yang dicatat terpisah | Telusuri klip dribble yang tertukar dengan layup sebelum menyusun latihan penetrasi. |
| Tembakan | Gabungkan `layup` dan `shoot` menjadi `shot` pada label asli dan prediksi | 1.348 FGA dengan probabilitas serta poin aktual | Pilih situasi akhir serangan untuk dibahas dalam latihan, kemudian tinjau teknik pada klip yang sesuai. |

Satu klip dapat memuat banyak pantulan. Satu tembakan yang terdeteksi pada latihan tidak mempunyai pasangan otomatis di ACB. Skor F1 menilai pengenalan aksi, sementara ROC-AUC menilai pengurutan probabilitas tembakan. Kedua angka tidak dirata-ratakan. Laporan contoh memakai **GatedMotionNet CPU seed 42**, sehingga contoh kesalahan mudah ditelusuri. Untuk perbandingan metode, gunakan tabel lima seed di atas.

## Latihan mandiri

<details>
<summary><strong>1. Hitung kembali perubahan macro-F1 dari JSON</strong></summary>

```powershell
$m = (Get-Content -Raw hasil/ablation/comparison.json | ConvertFrom-Json).models
$m.hybrid.runs | Format-Table seed, best_epoch, macro_f1, masked_macro_f1
[math]::Round($m.hybrid.macro_f1.mean - $m.cnn.macro_f1.mean, 4)
[math]::Round($m.hybrid.masked_macro_f1.mean - $m.cnn.masked_macro_f1.mean, 4)
```

Hasil bersih positif sekitar 0,0434. Selisih pada titik hilang sekitar −0,0694. Jelaskan mengapa kesimpulan tentang ketahanan model berbeda dari kesimpulan pada data bersih.

</details>

<details>
<summary><strong>2. Periksa apakah prediksi memang berasal dari laga yang ditahan</strong></summary>

```powershell
@'
import pandas as pd
p = pd.read_csv("ulang/skillcorner/predictions.csv")
assert p.groupby("game_id").fold.nunique().eq(1).all()
assert len(p) == 1348
print(p.groupby("fold").game_id.nunique())
print(p.groupby("attemptedPoints")[["made", "p_random_forest"]].mean())
print("Brier", ((p.p_random_forest - p.made) ** 2).mean())
'@ | & $py -
```

Setiap fold memuat dua laga uji. Brier random forest seharusnya mendekati 0,227. Lihat juga `folds` dalam JSON untuk memastikan laga uji tidak muncul dalam daftar laga latih fold yang sama.

</details>

<details>
<summary><strong>3. Rancang uji lanjutan tanpa memilih model dari skor uji</strong></summary>

Tuliskan lebih dahulu hipotesis, pembanding, dan metrik utama. Misalnya, apakah menutup sebagian sendi saat pelatihan memperbaiki macro-F1 saat titik hilang tanpa menurunkan skor bersih? Ubah hanya satu faktor, pertahankan urutan klip dan seed, dan gunakan validasi untuk memutuskan konfigurasi. Pakai subjek uji baru untuk mengukur generalisasi. Laporkan juga jika eksperimen tidak membaik.

</details>

### Perluasan opsional ke Henu-MultiSubjects

[Henu-MultiSubjects](https://huggingface.co/datasets/Henu-Software/Henu-MultiSubjects) memerlukan akses dari penyedia. **Belum ada hasil Henu pada repositori ini.** Adapter sudah diperiksa dengan data uji sintetis. Struktur arsip dan pemetaan identitas perlu diperiksa kembali ketika akses resmi tersedia.

Jika memiliki arsip resmi yang sudah diverifikasi, letakkan di `data/henu.zip`. Hanya buka berkas pickle yang dipercaya karena pemuatan pickle dapat mengeksekusi kode.

```powershell
& $py eksperimen/bandingkan.py --dataset henu --data data/henu.zip --trust-official-pickle --device cpu --split-seed 42 --output ulang/henu
```

Adapter membaca `train.pkl` dan `val.pkl`, lalu membentuk pembagian penelitian baru sekitar 60/20/20 menurut subjek. `--split-seed` mengatur pengelompokan peserta dan `--seeds` mengatur pengulangan pelatihan. Format ID yang dikenali ialah `nomor_d_urutan`, `nomor_p_urutan`, atau `nomor_s_urutan`. Bila identitas tidak tersurat, tambahkan `--subject-map data/mapping.csv` dengan kolom `clip_id,subject_id` dari sumber terverifikasi. Gunakan nama klip tanpa ekstensi. Kode menghentikan proses jika ada konflik ID, label tidak sesuai, atau partisi kehilangan kelas. Uji gangguan enam sendi dan skrip MiniRocket saat ini khusus HAA4D.

## Jika ada kendala

| Gejala | Langkah pemeriksaan |
| --- | --- |
| `$py` atau `$zip` kosong | Buka akar proyek dan definisikan lagi `$py = ".\.venv\Scripts\python.exe"` serta `$zip = "data/haa4d_primary_2d.zip"` pada sesi PowerShell baru. |
| `ModuleNotFoundError` | Cek `& $py -m pip check` dan lokasinya dengan `& $py -c "import sys; print(sys.executable)"`. Instal paket pada interpreter yang sama. |
| CUDA tidak terdeteksi | Gunakan `--device cpu` untuk perbandingan acuan. Periksa keluaran `nvidia-smi` dan versi PyTorch sebelum mencoba CUDA lagi. |
| SHA-256 arsip berubah | Pertahankan arsip lama, periksa versi sumber, lalu unduh ke `--output data/cek-haa4d.zip`. Jangan mengganti hash acuan tanpa mengaudit versi baru. |
| Skor berbeda | Cocokkan dataset, indeks partisi, perangkat, versi, seed, jumlah epoch, dan batch. Bandingkan matriks kesalahan sebelum menyimpulkan masalah. |
| `weights.pt` tidak ditemukan | Jalankan `skeleton.py --model hybrid` dengan argumen lengkap di langkah praktik. Skrip perbandingan hanya menyimpan ringkasan. |
| Ingin menguji video sendiri | Ekstrak dahulu koordinat dengan tata letak, urutan sendi, dan penanda titik hilang yang sesuai. Validasi pemetaan sendi. Proyek ini menerima lintasan skeleton 2D. |

## Rujukan

- [HAA4D, protokol data](https://cse.hkust.edu.hk/haa4d/dataset.html), [unduhan resmi](https://cse.hkust.edu.hk/haa4d/download.html), serta [tata letak sendi](https://github.com/Morris88826/HAA4D/blob/main/libs/skeleton.py#L27-L45) menjadi dasar pembacaan koordinat dan pembagian klip.
- [SkillCorner Basketball Open Data](https://github.com/SkillCorner/opendata-basketball) menyediakan kejadian pertandingan ACB. Periksa dokumentasi penyedia untuk definisi kejadian dan ketentuan penggunaan.
- [Henu-Software, Henu-MultiSubjects](https://huggingface.co/datasets/Henu-Software/Henu-MultiSubjects) menjelaskan format data perluasan lintas subjek dan prosedur akses.
- [Li dkk., IJCAI 2018](https://www.ijcai.org/proceedings/2018/109) membahas pembelajaran pola pose dan gerak dalam pengenalan aksi skeleton.
- [Do dan Kim, SkateFormer, ECCV 2024](https://arxiv.org/abs/2403.09508) menjelaskan perhatian pada partisi spasial dan temporal.
- [Dempster, Schmidt, dan Webb, MiniRocket, KDD 2021](https://doi.org/10.1145/3447548.3467231) menjadi dasar transformasi deret waktu. Eksperimen ini memakai varian multivariat dalam [sktime](https://github.com/sktime/sktime).

Repositori memuat kode, pengujian, konfigurasi dependensi, dan hasil agregat. Data asli tetap diperoleh dari penyedia masing-masing. Catat versi sumber, commit kode, perangkat, dan seed ketika menggunakan hasil dalam penelitian.
