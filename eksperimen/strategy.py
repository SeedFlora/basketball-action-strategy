"""Model field-goal success and summarize on-ball screens in SkillCorner ACB games."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SOURCE_COMMIT = "4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66"
SOURCE_URL = f"https://raw.githubusercontent.com/SkillCorner/opendata-basketball/{SOURCE_COMMIT}/data"
NUMERIC = [
    "distance",
    "closestDefDist",
    "shotClock",
    "startGameClock",
    "period",
    "dribblesBefore",
    "releaseTime",
    "attemptedPoints",
]
CATEGORICAL = ["region", "shotType"]
FEATURES = NUMERIC + CATEGORICAL


def download_if_missing(path, relative_url):
    if path.exists():
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(f"{SOURCE_URL}/{relative_url}", timeout=60) as response:
        contents = response.read()
    json.loads(contents)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(contents)
    temporary_path = Path(temporary.name)
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Pass --download to fetch the public release.")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_games(data_dir, download):
    index = data_dir / "matches.json"
    if download:
        download_if_missing(index, "matches.json")

    seen_games = set()
    for match in read_json(index):
        game_id = match["id"]
        if type(game_id) is not int or game_id in seen_games:
            raise ValueError(f"Invalid or repeated game ID: {game_id!r}")
        seen_games.add(game_id)
        filename = f"{game_id}_dynamic_events.json"
        path = data_dir / filename
        if download:
            download_if_missing(path, f"matches/{game_id}/{filename}")
        records = read_json(path)
        for table in ("shots", "free_throws", "chances", "picks", "turnovers", "drives", "dribbles"):
            events = records[table]
            if any(event["gameId"] != game_id for event in events):
                raise ValueError(f"{filename} contains {table} from another game.")
            if len({event["id"] for event in events}) != len(events):
                raise ValueError(f"Duplicate {table} IDs in {filename}.")
        yield match, records


def shot_value(shot):
    return 3 if shot["three"] else 2


def field_goal(shot):
    # Count a successful shot plus foul, but exclude a fouled miss from the FGA denominator.
    return shot["outcome"] or not shot["fouled"]


def record_shots(game_id, shots):
    for shot in shots:
        if not all(isinstance(shot[key], bool) for key in ("outcome", "three", "fouled")):
            raise ValueError(f"Shot {shot['id']} has an invalid outcome, point value or foul flag.")
        if not field_goal(shot):
            continue

        row = {name: shot.get(name) for name in FEATURES if name != "attemptedPoints"}
        row.update({
            "attemptedPoints": shot_value(shot),
            "game_id": game_id,
            "shot_id": shot["id"],
            "made": int(shot["outcome"]),
        })
        yield row


def validate_team_scores(match, shots, free_throws):
    points = Counter()
    for shot in shots:
        if shot["outcome"]:
            points[shot["offTeamId"]] += shot_value(shot)
    for attempt in free_throws:
        if not isinstance(attempt["outcome"], bool):
            raise ValueError(f"Free throw {attempt['id']} has an invalid outcome.")
        if attempt["outcome"]:
            points[attempt["offTeamId"]] += 1

    for side in ("home", "away"):
        team = match[f"{side}_team"]
        provider_score = match[f"{side}_score"]
        event_points = points[team["id"]]
        if event_points != provider_score:
            raise ValueError(f"Score mismatch in game {match['id']} for {team['name']}")
        yield {
            "game_id": match["id"],
            "team_id": team["id"],
            "team": team["name"],
            "event_points": event_points,
            "provider_score": provider_score,
        }


def events_by_chance(events):
    groups = defaultdict(list)
    for event in events:
        groups[event["chanceId"]].append(event)
    return groups


def screen_observations(game_id, records):
    chances = {chance["id"]: chance for chance in records["chances"]}
    shots = events_by_chance(records["shots"])
    free_throws = events_by_chance(records["free_throws"])
    turnovers = events_by_chance(records["turnovers"])
    screens = sorted(records["picks"], key=lambda row: (row["frame"], row["id"]))
    recorded = set()

    for screen in screens:
        chance_id = screen["chanceId"]
        chance = chances.get(chance_id)
        if chance_id in recorded or chance is None or not chance["usable"]:
            continue
        start, end = chance["startFrame"], chance["endFrame"]
        if start is None or end is None or not start <= screen["frame"] <= end:
            continue
        if screen["offTeamId"] != chance["offTeamId"]:
            continue
        recorded.add(chance_id)

        def follows_screen(event, frame_name):
            return (event["offTeamId"] == screen["offTeamId"]
                    and event[frame_name] is not None
                    and event[frame_name] >= screen["frame"])

        points = sum(
            shot_value(event) for event in shots[chance_id]
            if event["outcome"] and follows_screen(event, "startFrame")
        )
        points += sum(
            1 for event in free_throws[chance_id]
            if event["outcome"] and follows_screen(event, "frame")
        )
        yield {
            "game_id": game_id,
            "chance_id": chance_id,
            "screen_id": screen["id"],
            "coverage": screen["bhrDefType"] or "unknown",
            "points_after_screen_by_offense": points,
            "turnover_after_screen": int(any(
                follows_screen(event, "frame") for event in turnovers[chance_id]
            )),
        }


def make_models(seed):
    def with_features(estimator, scale=False):
        numeric = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler() if scale else "passthrough"),
        ])
        categories = OneHotEncoder(handle_unknown="ignore")
        transformer = ColumnTransformer([
            ("numeric", numeric, NUMERIC),
            ("category", categories, CATEGORICAL),
        ])
        return make_pipeline(transformer, estimator)

    return {
        "base_rate": DummyClassifier(strategy="prior"),
        "logistic": with_features(LogisticRegression(max_iter=1000), scale=True),
        "random_forest": with_features(
            RandomForestClassifier(
                n_estimators=200, max_depth=5, min_samples_leaf=12, random_state=seed,
                # Accumulate votes in a fixed tree order for reproducible probabilities.
                n_jobs=1,
            ),
        ),
    }


def evaluate(shots, seed):
    features = shots[FEATURES].copy()
    # JSON null may become None or NaN depending on pandas' string inference.
    features[CATEGORICAL] = features[CATEGORICAL].fillna("unknown")
    target = shots["made"]
    game_ids = shots["game_id"]
    if game_ids.nunique() < 5:
        raise ValueError("The prespecified protocol requires at least five complete games.")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    predictions = shots[["game_id", "shot_id", "made", "attemptedPoints"]].copy()
    fold_numbers = np.full(len(shots), -1, dtype=int)
    probabilities = {name: np.full(len(shots), np.nan) for name in make_models(seed)}
    folds = []
    for fold, (train, test) in enumerate(splitter.split(features, target, game_ids), start=1):
        train_games = set(game_ids.iloc[train])
        test_games = set(game_ids.iloc[test])
        if train_games & test_games:
            raise RuntimeError("At least one game appears in training and test in the same fold.")
        if target.iloc[train].nunique() != 2 or target.iloc[test].nunique() != 2:
            raise ValueError("A fold is missing a class for evaluation.")
        folds.append({
            "fold": fold,
            "train_games": sorted(int(game) for game in train_games),
            "test_games": sorted(int(game) for game in test_games),
            "test_n": len(test),
        })
        if np.any(fold_numbers[test] != -1):
            raise RuntimeError("A shot is in more than one test fold.")
        fold_numbers[test] = fold
        for model_name, model in make_models(seed).items():
            model.fit(features.iloc[train], target.iloc[train])
            probabilities[model_name][test] = model.predict_proba(features.iloc[test])[:, 1]

    predictions["fold"] = fold_numbers
    results = {}
    for model_name, probability in probabilities.items():
        if not np.isfinite(probability).all():
            raise RuntimeError(f"Missing out-of-fold prediction for {model_name}.")
        predictions[f"p_{model_name}"] = probability
        results[model_name] = {
            "roc_auc": float(roc_auc_score(target, probability)),
            "average_precision": float(average_precision_score(target, probability)),
            "brier": float(brier_score_loss(target, probability)),
        }
    for model_name in ("logistic", "random_forest"):
        predictions[f"ep_{model_name}"] = (
            predictions[f"p_{model_name}"] * predictions["attemptedPoints"]
        )
    return results, predictions, folds


def shot_summary(rows):
    attempts = len(rows)
    makes = int(rows["made"].sum())
    return {
        "n": attempts,
        "made": makes,
        "make_rate": makes / attempts if attempts else None,
        "points_per_attempt": float((rows["made"] * rows["attemptedPoints"]).mean())
        if attempts else None,
        "mean_expected_points_per_attempt": float(rows["ep_random_forest"].mean())
        if attempts else None,
    }


def action_summary(shots, counts):
    shot_type = shots["shotType"].str.lower()
    layup = shot_type.eq("layup")
    unmatched = shot_type.isna() | shot_type.isin(["", "unknown", "none"])
    return {
        "dribble": {
            "n": counts["dribbles"],
            "n_drive_events": counts["drives"],
            "description": "Individual dribble events in SkillCorner's dribbles table",
        },
        "layup": {**shot_summary(shots[layup]), "description": "Field goals of type layup"},
        "shoot": {
            **shot_summary(shots[~layup & ~unmatched]),
            "description": "Field goals with known shot type other than layup",
        },
        "shot_unknown": {
            **shot_summary(shots[unmatched]),
            "description": "Field goals with missing or unknown shot type",
        },
        "all_field_goals": shot_summary(shots),
    }


def run(data_dir, output_dir, download, seed):
    rows, scores, screen_rows = [], [], []
    counts = Counter()
    for match, records in read_games(data_dir, download):
        game = match["id"]
        rows.extend(record_shots(game, records["shots"]))
        scores.extend(validate_team_scores(match, records["shots"], records["free_throws"]))
        screen_rows.extend(screen_observations(game, records))
        counts.update({key: len(records[key]) for key in ("dribbles", "drives", "shots", "picks")})

    shots = pd.DataFrame(rows)
    if shots.empty or shots["shot_id"].duplicated().any():
        raise ValueError("Field-goal data are missing or contain duplicate shot IDs.")
    shots[NUMERIC] = shots[NUMERIC].apply(pd.to_numeric, errors="raise")
    results, predictions, folds = evaluate(shots, seed)
    screens = pd.DataFrame(screen_rows)
    screen_summary = screens.groupby("coverage", as_index=False).agg(
        n=("chance_id", "size"),
        n_games=("game_id", "nunique"),
        points_per_chance=("points_after_screen_by_offense", "mean"),
        turnover_rate=("turnover_after_screen", "mean"),
    )

    metrics = {
        "dataset": "SkillCorner Liga ACB 2025-2026",
        "source_commit": SOURCE_COMMIT,
        "n_games": int(shots["game_id"].nunique()),
        "n_attempts": len(shots),
        "n_recorded_shot_events": counts["shots"],
        "n_excluded_non_fga": counts["shots"] - len(shots),
        "n_team_scores_validated": len(scores),
        "make_rate": float(shots["made"].mean()),
        "features": FEATURES,
        "validation": "StratifiedGroupKFold, group=game_id, pooled out-of-fold predictions",
        "seed": seed,
        "folds": folds,
        "models": results,
        "action_summary": action_summary(
            shots.assign(ep_random_forest=predictions["ep_random_forest"]), counts
        ),
        "n_raw_screens": counts["picks"],
        "n_screen_chances": len(screens),
        "screen_summary": screen_summary.to_dict(orient="records"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    screen_summary.to_csv(output_dir / "screens.csv", index=False)
    screens.to_csv(output_dir / "screen_chances.csv", index=False)
    pd.DataFrame(scores).to_csv(output_dir / "team_scores.csv", index=False)
    print(f"{metrics['n_games']} matches, {metrics['n_attempts']} field-goal attempts. See {output_dir}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/skillcorner"))
    parser.add_argument("--output", type=Path, default=Path("hasil/skillcorner"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.data, args.output, args.download, args.seed)
