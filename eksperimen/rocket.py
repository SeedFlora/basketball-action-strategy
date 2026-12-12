"""Benchmark MiniRocket multivariat dan ridge pada klip HAA4D yang sama dengan CNN."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sktime.transformations.rocket import MiniRocketMultivariate

if __package__:
    from .skeleton import CLASSES, classification, load_haa4d, make_splits
else:
    from skeleton import CLASSES, classification, load_haa4d, make_splits


SEEDS = (42, 43, 44, 45, 46)
N_FRAMES = 32
N_FEATURES = 9996  # 119 fitur untuk tiap pola dari 84 kernel dasar MiniRocket.
ALPHA = 1.0


def benchmark(data_path):
    clips, excluded = load_haa4d(data_path, N_FRAMES)
    train, validation, test = make_splits(clips, "haa4d", 42)
    features = np.stack([clip.features for clip in clips])
    labels = np.array([clip.label for clip in clips])
    runs = []
    for seed in SEEDS:
        transform = MiniRocketMultivariate(num_kernels=N_FEATURES, n_jobs=1, random_state=seed)
        # Bias konvolusi serta parameter standardisasi ditaksir pada data latih saja.
        transform.fit(features[train])
        classifier = make_pipeline(StandardScaler(), RidgeClassifier(alpha=ALPHA))
        classifier.fit(transform.transform(features[train]), labels[train])
        run = {"seed": seed}
        for name, indices in (("validation", validation), ("test", test)):
            predicted = classifier.predict(transform.transform(features[indices]))
            run[name] = classification(labels[indices], predicted)
        runs.append(run)

    summary = {}
    for metric in ("macro_f1", "accuracy"):
        scores = [run["test"][metric] for run in runs]
        summary[metric] = {"mean": mean(scores), "sample_sd": stdev(scores)}
    return {
        "dataset": "haa4d",
        "pilot": True,
        "classes": CLASSES,
        "excluded_clips": excluded,
        "split": {
            "method": "official_HAA4D_clip_indices_00_07__08_09__10_19",
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "model": {
            "name": "MiniRocketMultivariate + StandardScaler + RidgeClassifier",
            "frames": N_FRAMES,
            "channels": features.shape[1],
            "features": N_FEATURES,
            "fixed_ridge_alpha": ALPHA,
        },
        "versions": {
            key: version(key) for key in ("numpy", "numba", "scikit-learn", "sktime")
        },
        "test_summary": summary,
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/haa4d_primary_2d.zip"))
    parser.add_argument("--output", type=Path, default=Path("hasil/rocket"))
    args = parser.parse_args()
    metrics = benchmark(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name, stats in metrics["test_summary"].items():
        print(f"{name}: {stats['mean']:.4f} (SD {stats['sample_sd']:.4f})")


if __name__ == "__main__":
    main()
