"""Build the action-level scouting report from independently evaluated models."""

import argparse
import json
from pathlib import Path


def read_metrics(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def number(value, precision=0):
    return f"{value:,.{precision}f}".translate(str.maketrans(".,", ",."))


def build_report(pose, match, comparison=None):
    shared = pose["shared_action_test"]["per_class"]
    detailed = pose["test"]["per_class"]
    actions = match["action_summary"]
    pose_name = "HAA4D (uji coba)" if pose["pilot"] else "Henu-MultiSubjects"
    shot = actions["all_field_goals"]
    dribble = actions["dribble"]
    dribble_pose = shared["dribble"]
    shot_pose = shared["shot"]

    lines = [
        "# Laporan integrasi aksi bola basket",
        "",
        f"Skeleton menggunakan **{pose_name}** dengan {pose['split']['test']['clips']} klip uji. "
        f"Model {pose['model']['name']} memakai seed {pose['seed']} pada {pose['device'].upper()}. "
        f"Analisis pertandingan mencakup **{match['n_games']} laga Liga ACB** dan "
        f"{number(match['n_attempts'])} percobaan tembakan yang memenuhi kriteria.",
        "",
        "## Pemetaan aksi untuk evaluasi latihan dan pertandingan",
        "",
        "Kelas `layup` dan `shoot` dari skeleton dipetakan ke kategori tembakan. "
        "ACB menghitung `dribble` pada level kejadian. Satu klip latihan dapat memuat "
        "beberapa pantulan, sehingga jumlah klip dan jumlah kejadian memakai penyebut masing-masing.",
        "",
        "| Aksi bersama | Uji pengenalan skeleton | Indikator pertandingan | Penggunaan dalam penelaahan |",
        "| --- | --- | --- | --- |",
        f"| Tembakan | F1 {number(shot_pose['f1-score'], 3)}, {int(shot_pose['support'])} klip | "
        f"{number(shot['made'])} masuk dari {number(shot['n'])} percobaan. "
        f"{number(shot['points_per_attempt'], 3)} poin aktual dan "
        f"{number(shot['mean_expected_points_per_attempt'], 3)} poin estimasi per percobaan. | "
        "Gunakan kelas tembakan untuk menandai klip latihan, lalu gunakan konteks tembakan ACB "
        "untuk memilih situasi yang akan disimulasikan dalam latihan. |",
        f"| Dribble | F1 {number(dribble_pose['f1-score'], 3)}, {int(dribble_pose['support'])} klip | "
        f"{number(dribble['n'])} kejadian dribble. Tabel drive mencatat {number(dribble['n_drive_events'])} aksi tersendiri. | "
        "Gunakan deteksi dribble untuk mengindeks klip latihan. Frekuensi dribble pertandingan memberi konteks aktivitas. |",
        "",
        "## Rincian model skeleton",
        "",
        "Angka ini berasal dari satu pelatihan." + (
            f" Ringkasan beberapa seed ada di [perbandingan model]({comparison})."
            if comparison else ""
        ),
        "",
        f"Macro-F1 tiga kelas **{number(pose['test']['macro_f1'], 3)}**. "
        f"Setelah kelas tembakan digabung, macro-F1 dua kategori menjadi "
        f"**{number(pose['shared_action_test']['macro_f1'], 3)}**.",
        "",
        "| Kelas sumber | Klip uji | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key in pose["classes"]:
        row = detailed[key]
        lines.append(
            f"| {key} | {int(row['support'])} | {number(row['precision'], 3)} | "
            f"{number(row['recall'], 3)} | {number(row['f1-score'], 3)} |"
        )
    lines.extend([
        "",
        "## Model keberhasilan tembakan",
        "",
        "Prediksi *out-of-fold* dievaluasi pada pertandingan yang ditahan dari pelatihan. "
        "Poin estimasi per percobaan dihitung dari probabilitas *random forest* "
        "dikalikan nilai dua atau tiga poin.",
        "",
        "| Model | ROC-AUC | Average precision | Brier |",
        "| --- | ---: | ---: | ---: |",
    ])
    model_names = {
        "base_rate": "Frekuensi dasar",
        "logistic": "Regresi logistik",
        "random_forest": "Random forest",
    }
    for key, name in model_names.items():
        row = match["models"][key]
        lines.append(
            f"| {name} | {number(row['roc_auc'], 3)} | {number(row['average_precision'], 3)} | "
            f"{number(row['brier'], 3)} |"
        )
    lines.extend([
        "",
        "### Tipe tembakan menurut anotasi ACB",
        "",
        "Tipe layup dapat dibaca pada kedua sumber. Kelompok tembakan lain di tabel ini "
        "mencakup beberapa tipe ACB sehingga analisis lintas sumber menggunakan kategori induk tembakan.",
        "",
        "| Tipe ACB | Percobaan | Masuk | Poin aktual per percobaan | Poin estimasi per percobaan |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for key, name in (("layup", "Layup"), ("shoot", "Tipe lain diketahui"), ("shot_unknown", "Tipe tidak diketahui")):
        row = actions[key]
        lines.append(
            f"| {name} | {number(row['n'])} | {number(row['made'])} | "
            f"{number(row['points_per_attempt'], 3)} | {number(row['mean_expected_points_per_attempt'], 3)} |"
        )
    lines.extend([
        "",
        "## Konteks screen terhadap pembawa bola",
        "",
        "Setiap baris menghitung peluang serangan setelah screen pertama yang memenuhi syarat. "
        "Poin dan turnover diukur setelah screen pada peluang yang sama. "
        "Tafsirkan selisih sebagai deskripsi sampel dan perhatikan jumlah peluang per kategori.",
        "",
        "| Pertahanan pembawa bola | Peluang | Laga | Poin per peluang | Turnover |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for row in sorted(match["screen_summary"], key=lambda item: -item["n"]):
        lines.append(
            f"| {row['coverage']} | {row['n']} | {row['n_games']} | "
            f"{number(row['points_per_chance'], 3)} | {number(100 * row['turnover_rate'], 1)}% |"
        )
    lines.extend([
        "",
        "## Cakupan bukti",
        "",
        "Indikator skeleton berlaku pada klip uji sumber pose. Indikator strategi berlaku pada "
        "laga ACB dalam sampel. Integrasi berlangsung di tingkat kategori aksi. "
        "Estimasi tembakan menggunakan fitur pertandingan dan perlu dievaluasi lagi untuk tim, liga, atau musim lain.",
        "",
        "[HAA4D](https://cse.hkust.edu.hk/haa4d/dataset.html) · "
        "[Henu-MultiSubjects](https://huggingface.co/datasets/Henu-Software/Henu-MultiSubjects) · "
        "[SkillCorner](https://github.com/SkillCorner/opendata-basketball)",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skeleton", type=Path, default=Path("hasil/skeleton-haa4d/metrics.json"))
    parser.add_argument("--strategy", type=Path, default=Path("hasil/skillcorner/metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("hasil/laporan-integrasi.md"))
    args = parser.parse_args()
    pose = read_metrics(args.skeleton)
    comparison = args.output.parent / "ablation/comparison.json"
    link = None
    if comparison.is_file():
        other = read_metrics(comparison)
        if (other["dataset"] == pose["dataset"] and other["split"] == pose["split"]
                and other["device"] == pose["device"] and other["frames"] == pose["model"]["frames"]):
            link = "ablation/comparison.json"
    report = build_report(pose, read_metrics(args.strategy), link)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
