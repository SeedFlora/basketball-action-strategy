"""Compare models on identical splits and training orders. Save all seeds."""

from argparse import Namespace
import json
from statistics import mean, stdev

import numpy as np
import torch

if __package__:
    from .model import VARIANTS
    from .skeleton import arguments, load_haa4d, prepare_data, train_model
else:
    from model import VARIANTS
    from skeleton import arguments, load_haa4d, prepare_data, train_model


MASK_SEEDS = (101, 102, 103)


def prepare_masked_tests(args, test_rows):
    masked = []
    if args.dataset == "haa4d":
        for seed in MASK_SEEDS:
            clips, _ = load_haa4d(args.data, args.frames, mask_seed=seed)
            features = np.stack([clips[row].features for row in test_rows])
            masked.append(torch.from_numpy(features))
    return masked


def summarize(values):
    return {"mean": mean(values), "sample_sd": stdev(values)}


def compare(args):
    data = prepare_data(args)
    stress_inputs = prepare_masked_tests(args, data[2]["test"])
    results = {
        "dataset": args.dataset,
        "split": data[3],
        "seeds": args.seeds,
        "epochs": args.epochs,
        "frames": args.frames,
        "batch_size": args.batch_size,
        "mask_seeds": list(MASK_SEEDS) if stress_inputs else [],
        "models": {},
    }
    for variant in VARIANTS:
        runs = []
        for seed in args.seeds:
            config = Namespace(**vars(args))
            config.seed = seed
            config.model = variant
            metrics, _ = train_model(config, data, stress_inputs)
            run = {
                "seed": seed,
                "best_epoch": metrics["model"]["best_epoch"],
                "validation_macro_f1": metrics["model"]["validation_macro_f1"],
                "macro_f1": metrics["test"]["macro_f1"],
                "accuracy": metrics["test"]["accuracy"],
                "confusion_matrix": metrics["test"]["confusion_matrix"],
            }
            if stress_inputs:
                run["per_mask_f1"] = metrics["masked_macro_f1"]
                run["masked_macro_f1"] = mean(run["per_mask_f1"])
            runs.append(run)
        summary = {
            "parameters": metrics["model"]["parameters"],
            "macro_f1": summarize([row["macro_f1"] for row in runs]),
            "accuracy": summarize([row["accuracy"] for row in runs]),
            "runs": runs,
        }
        if stress_inputs:
            summary["masked_macro_f1"] = summarize([row["masked_macro_f1"] for row in runs])
        results["models"][variant] = summary
        print(f"{variant:>14}  F1 {summary['macro_f1']['mean']:.4f}"
              f" +/- {summary['macro_f1']['sample_sd']:.4f}", flush=True)
    results["device"] = metrics["device"]
    results["majority_macro_f1"] = metrics["majority_baseline"]["macro_f1"]
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "comparison.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    compare(arguments(comparison=True))
