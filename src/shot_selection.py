"""Compare player-specific NBA shot choices with held-out logistic regression."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COLUMNS = ["player_name", "SHOT_DIST", "CLOSE_DEF_DIST", "PTS_TYPE", "SHOT_RESULT"]
MIN_SHOTS = 200


def load_shots(path):
    """Keep valid observed attempts and report the count after filtering."""
    raw = pd.read_csv(path, low_memory=False)
    missing = [column for column in COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))
    shots = raw[COLUMNS].copy()
    shots["player_name"] = shots["player_name"].astype("string").str.strip().str.lower().replace({"mnta ellis": "monta ellis"})
    for column in ("SHOT_DIST", "CLOSE_DEF_DIST", "PTS_TYPE"):
        shots[column] = pd.to_numeric(shots[column], errors="coerce")
    shots["SHOT_RESULT"] = shots["SHOT_RESULT"].astype("string").str.strip().str.lower()
    valid = (shots["player_name"].notna() & shots["player_name"].ne("") &
             np.isfinite(shots["SHOT_DIST"]) & (shots["SHOT_DIST"] >= 0) &
             np.isfinite(shots["CLOSE_DEF_DIST"]) & (shots["CLOSE_DEF_DIST"] >= 0) &
             shots["PTS_TYPE"].isin([2, 3]) & shots["SHOT_RESULT"].isin(["made", "missed"]))
    shots = shots.loc[valid].copy()
    shots["made"] = shots["SHOT_RESULT"].eq("made").astype(int)
    shots["PTS_TYPE"] = shots["PTS_TYPE"].astype(int)
    print(f"Loaded {len(raw):,} records; {len(shots):,} valid records remain ({len(raw)-len(shots):,} removed).")
    shots.attrs["cleaning"] = {"loaded": len(raw), "valid": len(shots), "removed": len(raw)-len(shots)}
    return shots


def eligible_players(shots):
    """Select players with sufficient examples of both shot values and results."""
    counts = shots.groupby("player_name").size().sort_values(ascending=False)
    return [name for name, count in counts.items() if count >= MIN_SHOTS and
            shots.loc[shots.player_name.eq(name), "made"].nunique() == 2 and
            shots.loc[shots.player_name.eq(name), "PTS_TYPE"].nunique() == 2]


def features(shots):
    """Use only observed basket and defender distances, with no interpolation."""
    return shots[["SHOT_DIST", "CLOSE_DEF_DIST"]].to_numpy(dtype=float)


def fit_player(shots, name):
    """Hold out 20 percent of observed attempts before fitting a player model."""
    player = shots.loc[shots.player_name.eq(name)].copy()
    if len(player) < MIN_SHOTS:
        raise ValueError(f"{name} has fewer than {MIN_SHOTS} valid shots")
    train, test = train_test_split(player, test_size=0.2, random_state=42, stratify=player["made"])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(features(train), train["made"])
    model.training_rows = train.index.to_numpy()
    model.test_rows = test.index.to_numpy()
    predicted = model.predict_proba(features(test))[:, 1]
    metrics = {"player": name, "valid_shots": len(player), "training_shots": len(train),
               "test_shots": len(test), "brier_error": float(brier_score_loss(test["made"], predicted)),
               "probability_mae": float(mean_absolute_error(test["made"], predicted)),
               "accuracy": float(np.mean((predicted >= 0.5) == test["made"].to_numpy()))}
    return model, metrics


def compare(model, choices):
    """Return predicted make probabilities and expected points in input order."""
    if len(choices) < 2:
        raise ValueError("Enter at least two shots")
    shots = pd.DataFrame(choices, columns=["SHOT_DIST", "CLOSE_DEF_DIST", "PTS_TYPE"])
    if (not np.isfinite(features(shots)).all() or
            (shots[["SHOT_DIST", "CLOSE_DEF_DIST"]] < 0).any().any() or
            not shots["PTS_TYPE"].isin([2, 3]).all()):
        raise ValueError("Distances must be nonnegative finite numbers; shot value must be 2 or 3")
    probabilities = model.predict_proba(features(shots))[:, 1]
    shots.insert(0, "shot", [f"Shot {i}" for i in range(1, len(shots) + 1)])
    shots["make_probability"] = probabilities
    shots["expected_points"] = probabilities * shots["PTS_TYPE"]
    return shots


def shot_mix(shots, name):
    """Report frequency of short twos, long twos, and threes."""
    player = shots.loc[shots.player_name.eq(name)]
    types = np.select([player.PTS_TYPE.eq(3), player.SHOT_DIST.lt(10)], ["3-point shot", "2-point shot <10 ft"], default="2-point shot >=10 ft")
    counts = pd.Series(types).value_counts().reindex(["2-point shot <10 ft", "2-point shot >=10 ft", "3-point shot"], fill_value=0)
    return pd.DataFrame({"attempts": counts, "share": counts / len(player)})


def plot_comparison(results, name, path):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    colors = ["#e9943a" if i == results.expected_points.idxmax() else "#315472" for i in results.index]
    ax.bar(results.shot, results.expected_points, color=colors)
    for i, row in results.iterrows():
        ax.text(i, row.expected_points + 0.025, f"{row.expected_points:.3f} pts\n{row.make_probability:.1%} make", ha="center", fontsize=9)
    ax.set_ylim(0, max(1.3, results.expected_points.max() * 1.3))
    ax.set_ylabel("Expected points per attempt")
    ax.set_title(f"{name.title()}: entered shot choices")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def interpolated_rates(shots, name):
    """Connect observed four-foot bins for display; never provide training data."""
    player = shots.loc[shots.player_name.eq(name)].copy()
    player["bin"] = (player.SHOT_DIST // 4).astype(int) * 4 + 2
    observed = player.groupby("bin").agg(rate=("made", "mean"), count=("made", "size"))
    observed = observed.loc[observed["count"] >= 10]
    if len(observed) < 2:
        return observed, np.array([]), np.array([])
    x = observed.index.to_numpy(dtype=float)
    grid = np.linspace(x.min(), x.max(), 120)
    values = interp1d(x, observed.rate.to_numpy(), kind="linear", bounds_error=True)(grid)
    return observed, grid, values


def plot_players(shots, models, names, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    for name in names:
        observed, grid, values = interpolated_rates(shots, name)
        if len(grid):
            ax.plot(grid, values * 100, label=name.title())
            ax.scatter(observed.index, observed.rate * 100, s=15)
    ax.set(xlabel="Shot distance (feet)", ylabel="Observed make rate (%)", title="Observed shooting by distance (lines interpolate plotted bins)", ylim=(0, 100))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def expected_points_check(shots, name, model):
    """Independently calculate expected points for ten observed attempts."""
    examples = shots.loc[shots.player_name.eq(name)].head(10)
    choices = examples[["SHOT_DIST", "CLOSE_DEF_DIST", "PTS_TYPE"]].to_numpy()
    results = compare(model, choices)
    scaler, regression = model.steps[0][1], model.steps[1][1]
    standardized = (choices[:, :2] - scaler.mean_) / scaler.scale_
    logits = standardized @ regression.coef_[0] + regression.intercept_[0]
    probability = 1 / (1 + np.exp(-logits))
    results["separate_expected_points"] = probability * choices[:, 2]
    results["absolute_difference"] = abs(results.expected_points - results.separate_expected_points)
    return results


def ask_choices():
    choices = []
    print("Enter at least two shots in feet. Leave shot distance blank to finish after two.")
    while True:
        value = input(f"Shot {len(choices)+1} distance from basket (ft): ").strip()
        if not value and len(choices) >= 2:
            break
        try:
            distance = float(value)
            defender = float(input("Closest defender distance (ft): ").strip())
            points = int(input("Shot value (2 or 3): ").strip())
            if not np.isfinite([distance, defender]).all() or min(distance, defender) < 0 or points not in (2, 3):
                raise ValueError
        except ValueError:
            print("Please enter nonnegative finite distances and a shot value of 2 or 3.")
            continue
        choices.append((distance, defender, points))
    return choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="Path to Kaggle NBA shot_logs.csv")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--player", help="Player name; omit to choose from the list")
    parser.add_argument("--shots", type=Path, help="Optional JSON array of [shot distance, defender distance, points] entries")
    args = parser.parse_args()
    shots = load_shots(args.csv)
    names = eligible_players(shots)
    if len(names) < 4:
        parser.error(f"CSV needs at least four players with {MIN_SHOTS} valid shots and both shot types/results; found {len(names)}")
    display = names[:8]
    print("Choose a player:")
    for i, name in enumerate(display, 1):
        print(f"  {i}. {name.title()} ({(shots.player_name == name).sum():,} shots)")
    if args.player:
        name = args.player.strip().lower()
        if name not in names:
            parser.error("Selected player is not eligible. Choose one displayed or another eligible name.")
    else:
        while True:
            try:
                pick = int(input("Player number: "))
                name = display[pick - 1] if 1 <= pick <= len(display) else None
                if name:
                    break
            except ValueError:
                pass
            print("Enter a number from the list.")
    args.output.mkdir(parents=True, exist_ok=True)
    model, metrics = fit_player(shots, name)
    print("\nShot frequency:\n" + shot_mix(shots, name).to_string(formatters={"share": "{:.1%}".format}))
    print("\nHeld-out error (lower is better): " + f"Brier {metrics['brier_error']:.4f}, probability MAE {metrics['probability_mae']:.4f} ({metrics['test_shots']} shots)")
    choices = json.loads(args.shots.read_text()) if args.shots else ask_choices()
    results = compare(model, choices)
    print("\nPredictions:\n" + results.to_string(index=False, formatters={"make_probability": "{:.1%}".format, "expected_points": "{:.3f}".format}))
    winner = results.loc[results.expected_points.idxmax()]
    print(f"\nRecommendation: {winner.shot} ({winner.expected_points:.3f} expected points). Ties go to the first shot.")
    plot_comparison(results, name, args.output / "shot_comparison.png")
    results.to_csv(args.output / "shot_comparison.csv", index=False)
    report = []
    for player_name in display:
        _, item = fit_player(shots, player_name)
        report.append(item)
    pd.DataFrame(report).to_csv(args.output / "held_out_errors.csv", index=False)
    plot_players(shots, None, display[:4], args.output / "players_by_distance.png")
    print(f"\nSaved charts and held-out error for {len(display)} players in {args.output}")


if __name__ == "__main__":
    main()
