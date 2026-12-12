"""Latih CNN temporal pada skeleton basket 2D dengan satu contoh per klip."""

import argparse
from time import perf_counter
from dataclasses import dataclass
import csv
import io
import json
from pathlib import Path
import pickle
import random
import re
from zipfile import BadZipFile, ZipFile

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

if __package__:
    from .model import GatedMotionNet, VARIANTS
else:
    from model import GatedMotionNet, VARIANTS


CLASSES = ("dribble", "layup", "shoot")
HENU_LABELS = {"d": 0, "p": 1, "s": 2}
HENU_FILENAME = re.compile(r"(?P<subject>\d+)_(?P<action>[dps])_(?P<clip>\d+)")
HAA4D_FILENAME = re.compile(r"basketball_(dribble|layup|shoot)_(\d+)\.npy")


@dataclass
class Clip:
    clip_id: str
    label: int
    features: np.ndarray
    subject: str | None = None
    official_index: int | None = None


def arguments(comparison=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("henu", "haa4d"), required=True)
    parser.add_argument("--data", type=Path, required=True, help="ZIP resmi atau folder hasil ekstraksi")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--split-seed", type=int, default=42, help="Pemisahan peserta Henu")
    if comparison:
        parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    else:
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--model", choices=VARIANTS, default="cnn")
    parser.add_argument(
        "--subject-map",
        type=Path,
        help="CSV Henu (clip_id,subject_id) bila identitas pada nama klip tidak dapat dibaca",
    )
    parser.add_argument(
        "--trust-official-pickle",
        action="store_true",
        help="Izinkan pembacaan pickle hanya dari arsip resmi Henu yang sudah diverifikasi",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.frames < 4 or args.batch_size < 1:
        parser.error("Gunakan --epochs >= 1, --frames >= 4, dan --batch-size >= 1.")
    if not args.data.exists():
        parser.error(f"Lokasi data belum tersedia: {args.data}")
    if args.dataset == "henu" and not args.trust_official_pickle:
        parser.error("Untuk arsip Henu resmi, tambahkan --trust-official-pickle setelah memverifikasi sumbernya.")
    if comparison and (len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds)):
        parser.error("Pilih minimal dua seed berbeda tanpa pengulangan.")
    return args


def normalize_pose(pose, frames, valid=None, hip_indices=None):
    if pose.ndim != 3 or pose.shape[2] != 2 or pose.shape[0] == 0:
        raise ValueError(f"Skeleton 2D harus berbentuk [T, V, 2], ditemukan {pose.shape}.")
    observed = np.isfinite(pose).all(axis=2) & np.any(pose != 0, axis=2)
    if valid is not None:
        observed &= valid
    times = np.arange(len(pose))
    complete_frames = np.flatnonzero(observed.sum(axis=1) >= 2)
    if not len(complete_frames):
        return None

    centers, scales = [], []
    for frame in complete_frames:
        points = pose[frame, observed[frame]]
        if hip_indices is not None and observed[frame, hip_indices].all():
            centers.append(pose[frame, hip_indices].mean(axis=0))
        else:
            centers.append(np.median(points, axis=0))
        scales.append(np.linalg.norm(np.ptp(points, axis=0)))
    scale = np.median(scales)
    if not np.isfinite(scale) or scale <= 1e-6:
        return None

    center = np.column_stack([np.interp(times, complete_frames, axis) for axis in np.asarray(centers).T])
    aligned = (pose - center[:, None, :]) / scale
    sample_times = np.linspace(0, len(pose) - 1, frames)
    joint_features = np.zeros((frames, pose.shape[1], 3), dtype=np.float32)
    joint_features[..., 2] = observed[np.rint(sample_times).astype(int)]
    for joint in range(pose.shape[1]):
        known_times = times[observed[:, joint]]
        if len(known_times):
            for coordinate in range(2):
                known_values = aligned[known_times, joint, coordinate]
                joint_features[:, joint, coordinate] = np.interp(sample_times, known_times, known_values)
    return joint_features.reshape(frames, -1).T.copy()


def load_haa4d(path, frames, mask_seed=None):
    clips = []
    rng = np.random.default_rng(mask_seed) if mask_seed is not None else None
    if path.is_dir():
        members = [(file.name, file.read_bytes()) for file in path.rglob("basketball_*.npy")]
    else:
        with ZipFile(path) as archive:
            members = [
                (Path(member).name, archive.read(member))
                for member in archive.namelist()
                if HAA4D_FILENAME.fullmatch(Path(member).name)
            ]
    for file_name, contents in sorted(members):
        match = HAA4D_FILENAME.fullmatch(file_name)
        if not match:
            continue
        action, index = match.groups()
        pose = np.load(io.BytesIO(contents), allow_pickle=False)
        if pose.shape[1:] != (17, 2):
            raise ValueError(f"{file_name}: gunakan ZIP skeleton HAA4D 2D, ditemukan {pose.shape}.")
        if rng is not None and int(index) >= 10:
            # Hide points on raw test clips before any centering, scale estimation or filling.
            span = len(pose) // 2
            start = rng.integers(len(pose) - span + 1)
            joints = rng.choice(17, size=6, replace=False)
            pose[start:start + span, joints, :] = 0
        # The official HAA4D layout lists the right and left hips at indices 1 and 4.
        features = normalize_pose(pose, frames, hip_indices=(1, 4))
        if features is None:
            raise ValueError(f"{file_name}: tidak ada pose yang bisa dinormalisasi.")
        clips.append(Clip(Path(file_name).stem, CLASSES.index(action), features, official_index=int(index)))
    expected = {(label, index) for label in range(len(CLASSES)) for index in range(20)}
    observed = {(clip.label, clip.official_index) for clip in clips}
    if observed != expected or len(clips) != len(expected):
        raise ValueError("Gunakan ZIP skeleton 2D kelas utama yang memuat tepat 20 klip untuk tiap kelas.")
    return clips, 0


def load_subject_map(path):
    if path is None:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"clip_id", "subject_id"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV pemetaan subjek harus memiliki kolom clip_id dan subject_id.")
        lookup = {}
        for row in reader:
            clip_id = row["clip_id"].strip()
            subject = row["subject_id"].strip()
            if not clip_id or not subject or clip_id in lookup:
                raise ValueError(f"Baris pemetaan subjek kosong atau berulang: {clip_id!r}.")
            lookup[clip_id] = str(int(subject)) if subject.isdecimal() else subject
        return lookup


def load_henu_annotations(path):
    annotations = []
    expected = ("train.pkl", "val.pkl")
    if path.is_dir():
        for name in expected:
            candidates = list(path.rglob(name))
            if len(candidates) != 1:
                raise ValueError(f"Folder Henu harus memuat tepat satu {name}.")
            with candidates[0].open("rb") as file:
                annotations.extend(unpack_henu(pickle.load(file), name))
    else:
        with ZipFile(path) as archive:
            for name in expected:
                candidates = [item for item in archive.namelist() if Path(item).name == name]
                if len(candidates) != 1:
                    raise ValueError(f"ZIP Henu harus memuat tepat satu {name}.")
                with archive.open(candidates[0]) as file:
                    annotations.extend(unpack_henu(pickle.load(file), name))
    return annotations


def unpack_henu(payload, file_name):
    if isinstance(payload, dict):
        payload = payload.get("annotations")
    if not isinstance(payload, (list, tuple)) or not payload:
        raise ValueError(f"{file_name}: diharapkan daftar anotasi MMAction2.")
    return payload


def load_henu(path, frames, subject_map_path):
    subject_lookup = load_subject_map(subject_map_path)
    clips, excluded = [], 0
    seen_ids = set()
    for entry in load_henu_annotations(path):
        if not isinstance(entry, dict) or not {"label", "keypoint"}.issubset(entry):
            raise ValueError("Setiap anotasi Henu harus memiliki label dan keypoint.")
        raw_id = entry.get("frame_dir") or entry.get("filename")
        if not raw_id:
            raise ValueError("Setiap anotasi Henu harus memiliki frame_dir atau filename.")
        clip_id = Path(str(raw_id).replace("\\", "/")).stem
        if clip_id in seen_ids:
            raise ValueError(f"ID klip Henu muncul lebih dari sekali: {clip_id}")
        seen_ids.add(clip_id)
        name = HENU_FILENAME.fullmatch(clip_id)
        label = int(entry["label"])
        if label not in range(len(CLASSES)) or (name and HENU_LABELS[name["action"]] != label):
            raise ValueError(f"Label Henu tidak cocok dengan dokumentasi: {clip_id}, label {label}.")
        subject = subject_lookup.get(clip_id)
        if name:
            official_subject = str(int(name["subject"]))
            if subject and subject != official_subject:
                raise ValueError(f"Subjek pada CSV bertentangan dengan nama klip {clip_id}.")
            subject = official_subject
        if not subject:
            raise ValueError(
                f"Subjek klip {clip_id!r} tidak dapat diverifikasi. "
                "Gunakan --subject-map dengan pemetaan resmi yang sudah diperiksa."
            )
        pose = np.asarray(entry["keypoint"], dtype=np.float32)
        if pose.ndim == 3:
            pose = pose[None]
        if pose.ndim != 4 or pose.shape[0] == 0 or pose.shape[-1] != 2:
            raise ValueError(f"{clip_id}: keypoint harus berbentuk [M,T,V,2], ditemukan {pose.shape}.")
        confidence = entry.get("keypoint_score")
        if confidence is None:
            confidence = (np.isfinite(pose).all(axis=-1) & np.any(pose != 0, axis=-1)).astype(np.float32)
        else:
            confidence = np.asarray(confidence, dtype=np.float32)
            if confidence.ndim == 2 and pose.shape[0] == 1:
                confidence = confidence[None]
            if confidence.shape != pose.shape[:-1]:
                raise ValueError(f"{clip_id}: ukuran keypoint_score tidak cocok: {confidence.shape}.")
        confidence = np.nan_to_num(confidence, nan=0.0, posinf=0.0, neginf=0.0)
        main = np.argmax(confidence.sum(axis=(1, 2)))
        features = normalize_pose(pose[main], frames, confidence[main] > 0)
        if features is None:
            excluded += 1
            continue
        clips.append(Clip(clip_id, label, features, subject=subject))
    return clips, excluded


def make_splits(clips, dataset, seed):
    rows = np.arange(len(clips))
    if dataset == "haa4d":
        indices = np.array([clip.official_index for clip in clips])
        return rows[indices < 8], rows[(indices >= 8) & (indices < 10)], rows[indices >= 10]

    labels = np.array([clip.label for clip in clips])
    groups = np.array([clip.subject for clip in clips])
    if len(set(groups)) < 5:
        raise ValueError("Diperlukan minimal lima subjek terverifikasi untuk split Henu.")
    first = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    development, test = next(first.split(rows, labels, groups))
    second = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 1)
    train, validation = next(second.split(development, labels[development], groups[development]))
    return development[train], development[validation], test


class TemporalCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(128, len(CLASSES)))

    def forward(self, inputs):
        hidden = self.temporal(inputs)
        summaries = torch.cat((hidden.mean(dim=-1), hidden.amax(dim=-1)), dim=1)
        return self.classifier(summaries)


def classification(expected, predicted, class_names=CLASSES):
    labels = list(range(len(class_names)))
    report = classification_report(
        expected, predicted, labels=labels, target_names=class_names, zero_division=0, output_dict=True
    )
    return {
        "macro_f1": report["macro avg"]["f1-score"],
        "accuracy": accuracy_score(expected, predicted),
        "confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
        "per_class": {name: report[name] for name in class_names},
    }


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    guesses = [model(inputs.to(device)).argmax(dim=1).cpu() for inputs, _ in loader]
    return torch.cat(guesses).numpy()


def prepare_data(args):
    if args.dataset == "henu":
        clips, excluded = load_henu(args.data, args.frames, args.subject_map)
        split_method = "stratified_group_by_verified_subject"
    else:
        clips, excluded = load_haa4d(args.data, args.frames)
        split_method = "official_HAA4D_clip_indices_00_07__08_09__10_19"
    train, validation, test = make_splits(clips, args.dataset, args.split_seed)
    partitions = {"train": train, "validation": validation, "test": test}
    labels = np.array([clip.label for clip in clips], dtype=np.int64)
    split = {"method": split_method}
    for name, rows in partitions.items():
        counts = np.bincount(labels[rows], minlength=len(CLASSES))
        if not np.all(counts):
            raise ValueError(f"Split {name} tidak mempunyai perwakilan semua kelas: {counts.tolist()}.")
        split[name] = {"clips": len(rows), "per_class": dict(zip(CLASSES, counts.tolist()))}
        if args.dataset == "henu":
            split[name]["subjects"] = len({clips[row].subject for row in rows})
    if args.dataset == "henu":
        subject_sets = [{clips[row].subject for row in part} for part in partitions.values()]
        if len(set.union(*subject_sets)) != sum(map(len, subject_sets)):
            raise ValueError("Pemisahan gagal: subjek sama muncul di lebih dari satu split.")
        split["seed"] = args.split_seed
    inputs = torch.from_numpy(np.stack([clip.features for clip in clips]))
    return inputs, labels, partitions, split, excluded


def train_model(args, data, stress_inputs=()):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA tidak tersedia pada instalasi PyTorch ini. Gunakan --device cpu.")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(min(2, torch.get_num_threads()))
    else:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.reset_peak_memory_stats(device)

    inputs, labels, partitions, split, excluded = data
    train, validation, test = partitions["train"], partitions["validation"], partitions["test"]
    targets = torch.from_numpy(labels)
    channels = inputs.shape[1]
    if args.model == "cnn":
        model = TemporalCNN(channels)
    else:
        model = GatedMotionNet(channels, len(CLASSES), args.model)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    counts = torch.bincount(targets[train], minlength=len(CLASSES))
    weights = counts.sum() / (len(CLASSES) * counts.float())
    loss_function = nn.CrossEntropyLoss(weight=weights.to(device))
    datasets = {name: TensorDataset(inputs[rows], targets[rows]) for name, rows in partitions.items()}
    loaders = {
        name: DataLoader(dataset, batch_size=args.batch_size, shuffle=name == "train",
                         generator=torch.Generator().manual_seed(args.seed))
        for name, dataset in datasets.items()
    }

    best_score, best_epoch, best_state = -1.0, 0, None
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch, target in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(batch.to(device)), target.to(device))
            loss.backward()
            optimizer.step()
        predicted = predict(model, loaders["validation"], device)
        score = f1_score(labels[validation], predicted, labels=range(len(CLASSES)), average="macro")
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    elapsed = perf_counter() - started
    model.load_state_dict(best_state)
    test_labels = labels[test]
    test_predicted = predict(model, loaders["test"], device)
    majority = int(counts.argmax())
    shared_classes = ("dribble", "shot")
    metrics = {
        "dataset": args.dataset,
        "pilot": args.dataset == "haa4d",
        "classes": CLASSES,
        "excluded_clips": excluded,
        "split": split,
        "seed": args.seed,
        "device": device.type,
        "model": {
            "name": type(model).__name__,
            "variant": args.model,
            "training_seconds": elapsed,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "frames": args.frames,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "best_epoch": best_epoch,
            "validation_macro_f1": best_score,
            "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        },
        "test": classification(test_labels, test_predicted),
        "shared_action_test": {
            "classes": shared_classes,
            **classification((test_labels != 0).astype(int), (test_predicted != 0).astype(int), shared_classes),
        },
        "majority_baseline": classification(test_labels, np.full(len(test), majority)),
    }
    if stress_inputs:
        scores = []
        for masked in stress_inputs:
            loader = DataLoader(TensorDataset(masked, targets[test]), batch_size=args.batch_size)
            guesses = predict(model, loader, device)
            scores.append(classification(test_labels, guesses)["macro_f1"])
        metrics["masked_macro_f1"] = scores
    checkpoint = {"state_dict": best_state, "channels": channels, "classes": CLASSES,
                  "frames": args.frames, "variant": args.model, "dataset": args.dataset}
    return metrics, checkpoint


def run(args):
    metrics, checkpoint = train_model(args, prepare_data(args))
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output / "weights.pt")
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{args.dataset}: macro F1 {metrics['test']['macro_f1']:.3f} | {metrics_path}")


if __name__ == "__main__":
    try:
        run(arguments())
    except (OSError, ValueError, pickle.UnpicklingError, BadZipFile) as error:
        raise SystemExit(str(error)) from error
