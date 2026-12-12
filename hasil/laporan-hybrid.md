# Laporan integrasi aksi bola basket

Skeleton menggunakan **HAA4D (uji coba)** dengan 30 klip uji. Model GatedMotionNet memakai seed 42 pada CPU. Analisis pertandingan mencakup **10 laga Liga ACB** dan 1.348 percobaan tembakan yang memenuhi kriteria.

## Pemetaan aksi untuk evaluasi latihan dan pertandingan

Kelas `layup` dan `shoot` dari skeleton dipetakan ke kategori tembakan. ACB menghitung `dribble` pada level kejadian. Satu klip latihan dapat memuat beberapa pantulan, sehingga jumlah klip dan jumlah kejadian memakai penyebut masing-masing.

| Aksi bersama | Uji pengenalan skeleton | Indikator pertandingan | Penggunaan dalam penelaahan |
| --- | --- | --- | --- |
| Tembakan | F1 0,833, 20 klip | 606 masuk dari 1.348 percobaan. 1,031 poin aktual dan 1,034 poin estimasi per percobaan. | Gunakan kelas tembakan untuk menandai klip latihan, lalu gunakan konteks tembakan ACB untuk memilih situasi yang akan disimulasikan dalam latihan. |
| Dribble | F1 0,333, 10 klip | 13.962 kejadian dribble. Tabel drive mencatat 660 aksi tersendiri. | Gunakan deteksi dribble untuk mengindeks klip latihan. Frekuensi dribble pertandingan memberi konteks aktivitas. |

## Rincian model skeleton

Angka ini berasal dari satu pelatihan. Ringkasan beberapa seed ada di [perbandingan model](ablation/comparison.json).

Macro-F1 tiga kelas **0,594**. Setelah kelas tembakan digabung, macro-F1 dua kategori menjadi **0,583**.

| Kelas sumber | Klip uji | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| dribble | 10 | 1,000 | 0,200 | 0,333 |
| layup | 10 | 0,471 | 0,800 | 0,593 |
| shoot | 10 | 0,818 | 0,900 | 0,857 |

## Model keberhasilan tembakan

Prediksi *out-of-fold* dievaluasi pada pertandingan yang ditahan dari pelatihan. Poin estimasi per percobaan dihitung dari probabilitas *random forest* dikalikan nilai dua atau tiga poin.

| Model | ROC-AUC | Average precision | Brier |
| --- | ---: | ---: | ---: |
| Frekuensi dasar | 0,486 | 0,441 | 0,248 |
| Regresi logistik | 0,631 | 0,615 | 0,234 |
| Random forest | 0,643 | 0,635 | 0,227 |

### Tipe tembakan menurut anotasi ACB

Tipe layup dapat dibaca pada kedua sumber. Kelompok tembakan lain di tabel ini mencakup beberapa tipe ACB sehingga analisis lintas sumber menggunakan kategori induk tembakan.

| Tipe ACB | Percobaan | Masuk | Poin aktual per percobaan | Poin estimasi per percobaan |
| --- | ---: | ---: | ---: | ---: |
| Layup | 494 | 306 | 1,239 | 1,216 |
| Tipe lain diketahui | 828 | 291 | 0,912 | 0,930 |
| Tipe tidak diketahui | 26 | 9 | 0,885 | 0,928 |

## Konteks screen terhadap pembawa bola

Setiap baris menghitung peluang serangan setelah screen pertama yang memenuhi syarat. Poin dan turnover diukur setelah screen pada peluang yang sama. Tafsirkan selisih sebagai deskripsi sampel dan perhatikan jumlah peluang per kategori.

| Pertahanan pembawa bola | Peluang | Laga | Poin per peluang | Turnover |
| --- | ---: | ---: | ---: | ---: |
| over | 696 | 10 | 0,892 | 11,6% |
| under | 220 | 10 | 0,859 | 10,5% |
| switch | 122 | 10 | 0,738 | 13,9% |
| ice | 9 | 5 | 1,444 | 11,1% |
| blitz | 4 | 3 | 0,500 | 0,0% |

## Cakupan bukti

Indikator skeleton berlaku pada klip uji sumber pose. Indikator strategi berlaku pada laga ACB dalam sampel. Integrasi berlangsung di tingkat kategori aksi. Estimasi tembakan menggunakan fitur pertandingan dan perlu dievaluasi lagi untuk tim, liga, atau musim lain.

[HAA4D](https://cse.hkust.edu.hk/haa4d/dataset.html) · [Henu-MultiSubjects](https://huggingface.co/datasets/Henu-Software/Henu-MultiSubjects) · [SkillCorner](https://github.com/SkillCorner/opendata-basketball)
