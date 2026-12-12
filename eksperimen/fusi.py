"""Compare linear readouts of frozen neural and MiniRocket representations."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sktime.transformations.rocket import MiniRocketMultivariate
import torch

if __package__:
    from .bandingkan import MASK_SEEDS, prepare_masked_tests, summarize
    from .model import GatedMotionNet
    from .rocket import ALPHA, N_FEATURES, N_FRAMES, SEEDS
    from .skeleton import CLASSES, classification, prepare_data, train_model
else:
    from bandingkan import MASK_SEEDS, prepare_masked_tests, summarize
    from model import GatedMotionNet
    from rocket import ALPHA, N_FEATURES, N_FRAMES, SEEDS
    from skeleton import CLASSES, classification, prepare_data, train_model


def balanced_block(values, train):
    scaler = StandardScaler().fit(values[train])
    varying = np.count_nonzero(scaler.var_ > 0)
    if not varying:
        raise ValueError("Representasi latih konstan pada semua kolom.")
    return scaler.transform(values) / np.sqrt(varying)


def evaluate_readout(values, labels, split, n_patterns):
    train, validation, test = split["train"], split["validation"], split["test"]
    classifier = RidgeClassifier(alpha=ALPHA).fit(values[train], labels[train])
    results = {}
    for name, rows in (("validation", validation), ("test", test)):
        results[name] = classification(labels[rows], classifier.predict(values[rows]))
    masked_scores = []
    for masked in np.split(values[len(labels):], n_patterns):
        scores = classification(labels[test], classifier.predict(masked))
        masked_scores.append(scores["macro_f1"])
    return {
        "macro_f1": results["test"]["macro_f1"],
        "accuracy": results["test"]["accuracy"],
        "confusion_matrix": results["test"]["confusion_matrix"],
        "validation_macro_f1": results["validation"]["macro_f1"],
        "per_mask_f1": masked_scores,
        "masked_macro_f1": mean(masked_scores),
    }


def experiment(path):
    config = argparse.Namespace(
        dataset="haa4d", data=path, frames=N_FRAMES, device="cpu",
        model="hybrid", split_seed=42, batch_size=8, epochs=30,
    )
    data = prepare_data(config)
    clean, labels, split, split_info, _ = data
    masked = prepare_masked_tests(config, split["test"])
    # The first rows keep their original indices. The appended rows are test only.
    inputs = torch.cat([clean, *masked])
    train = split["train"]
    runs = {name: [] for name in ("rocket", "rocket_balanced", "pose_balanced", "fusion")}
    for seed in SEEDS:
        config.seed = seed
        metrics, checkpoint = train_model(config, data)
        encoder = GatedMotionNet(checkpoint["channels"], len(CLASSES))
        encoder.load_state_dict(checkpoint["state_dict"])
        encoder.eval()
        with torch.no_grad():
            neural = encoder.encode(inputs).numpy()
        transform = MiniRocketMultivariate(num_kernels=N_FEATURES, n_jobs=1, random_state=seed)
        transform.fit(clean[train].numpy())
        rocket = np.asarray(transform.transform(inputs.numpy()))
        scaled_rocket = balanced_block(rocket, train)
        scaled_pose = balanced_block(neural, train)
        variants = {
            "rocket": StandardScaler().fit(rocket[train]).transform(rocket),
            "rocket_balanced": scaled_rocket,
            "pose_balanced": scaled_pose,
            "fusion": np.column_stack((scaled_rocket, scaled_pose)),
        }
        for name, values in variants.items():
            result = evaluate_readout(values, labels, split, len(masked))
            runs[name].append({"seed": seed, **result})
        print(f"Seed {seed}, checkpoint {metrics['model']['best_epoch']}, "
              f"F1 fusi {runs['fusion'][-1]['macro_f1']:.4f}", flush=True)

    results = {
        "dataset": "haa4d", "pilot": True, "device": "cpu", "split": split_info,
        "mask_seeds": MASK_SEEDS, "seeds": SEEDS, "alpha": ALPHA,
        "embedding_width": neural.shape[1], "rocket_width": rocket.shape[1], "models": {},
    }
    for name, trials in runs.items():
        stats = {metric: summarize([row[metric] for row in trials])
                 for metric in ("macro_f1", "accuracy", "masked_macro_f1")}
        results["models"][name] = {**stats, "runs": trials}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/haa4d_primary_2d.zip"))
    parser.add_argument("--output", type=Path, default=Path("hasil/fusi"))
    args = parser.parse_args()
    results = experiment(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
