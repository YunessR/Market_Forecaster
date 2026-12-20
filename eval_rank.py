"""Evaluate saved Optuna checkpoints by daily cross-sectional Rank IC.

Place beside training.py. No training, no modifications to the Optuna study.
"""
from pathlib import Path
from datetime import datetime
import csv
import json

import numpy as np
from scipy.stats import rankdata

# SETTINGS
search_name = "mlp_bayesian_04"
batch_size = 128
min_stocks = 20
device_name = "auto"  # "cpu", "cuda", or "auto"
hac_lags = 20


def rank_ic(predicted, actual, mask):
    """One Spearman correlation per day; ties receive average ranks."""
    scores = np.full(len(actual), np.nan)
    counts = np.zeros(len(actual), dtype=int)
    for i in range(len(actual)):
        valid = mask[i] & np.isfinite(predicted[i]) & np.isfinite(actual[i])
        counts[i] = valid.sum()
        if counts[i] < min_stocks:
            continue
        p = rankdata(predicted[i, valid])
        a = rankdata(actual[i, valid])
        p -= p.mean()
        a -= a.mean()
        denominator = np.linalg.norm(p) * np.linalg.norm(a)
        if denominator > 0:
            scores[i] = np.dot(p, a) / denominator
    return scores, counts


def summarize(name, scores, counts):
    valid = np.isfinite(scores)
    n = int(valid.sum())
    result = dict(model=name, days=n, mean_stocks=float(counts[valid].mean()) if n else np.nan,
                  mean_ic=np.nan, std_ic=np.nan, icir=np.nan,
                  positive_days_pct=np.nan, ci_low=np.nan, ci_high=np.nan)
    if not n:
        return result
    s = scores[valid]
    mean = s.mean()
    std = s.std(ddof=1) if n > 1 else np.nan
    result.update(mean_ic=mean, std_ic=std, icir=mean/std if std > 0 else np.nan,
                  positive_days_pct=100 * np.mean(s > 0))
    # Approximate Newey-West confidence interval with missing days
    # retained in their original positions rather than compressing time.
    if n > 1:
        residual = np.where(valid, scores - mean, 0.0)
        lag = min(hac_lags, len(scores)-1)
        variance = np.dot(residual, residual)
        for k in range(1, lag + 1):
            variance += 2 * (1 - k/(lag+1)) * np.dot(residual[k:], residual[:-k])
        se = np.sqrt(max(variance, 0)) / n
        result.update(ci_low=mean-1.96*se, ci_high=mean+1.96*se)
    return result


def main():
    import torch
    from training import MarketForecaster, data_dir, project_dir

    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto" else device_name
    )
    checkpoint_dir = project_dir / "checkpoints" / search_name
    checkpoints = sorted(checkpoint_dir.glob("trial_*.pth"))
    if not checkpoints:
        raise FileNotFoundError(f"No saved trials in {checkpoint_dir}")

    # Only validation inputs are brought into memory for inference.
    X = np.load(data_dir / "X.npy", mmap_mode="r")
    Y = np.load(data_dir / "Y.npy", mmap_mode="r")
    mask = np.load(data_dir / "target_mask.npy", mmap_mode="r")
    train = np.load(data_dir / "train_indices.npy")
    val = np.sort(np.load(data_dir / "val_indices.npy"))
    assert X.ndim == Y.ndim == 2 and len(X) == len(Y)
    assert Y.shape == mask.shape
    assert len(train) and len(val) and train.max() < val.min()
    assert len(np.unique(val)) == len(val) and val.min() > 0
    actual = Y[val]
    valid = mask[val].astype(bool) & np.isfinite(actual)

    # Fixed per-stock score learned entirely from training-period labels.
    train_y = Y[train]
    train_valid = mask[train].astype(bool) & np.isfinite(train_y)
    totals = np.where(train_valid, train_y, 0).sum(axis=0, dtype=np.float64)
    counts = train_valid.sum(axis=0)
    historical_mean = np.divide(totals, counts, out=np.full(Y.shape[1], np.nan),
                                where=counts > 0)
    del train_y, train_valid

    # Y[t] is the return realized on t+1, so Y[t-1] is known on t.
    previous = Y[val - 1]
    previous_valid = mask[val - 1].astype(bool) & np.isfinite(previous)
    common = valid & previous_valid & np.isfinite(historical_mean)[None, :]
    scores_by_name = {}
    summaries = []

    def report(name, predictions):
        for label, use_mask in [("available", valid), ("matched", common)]:
            scores, n_stocks = rank_ic(predictions, actual, use_mask)
            key = f"{name} ({label})"
            scores_by_name[key] = (scores, n_stocks)
            r = summarize(key, scores, n_stocks)
            summaries.append(r)
            print(f"{key:38s} | IC {r['mean_ic']:+.6f} | "
                  f"ICIR {r['icir']:+.4f} | positive {r['positive_days_pct']:.2f}% | "
                  f"95% CI [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}] | "
                  f"days {r['days']} | avg stocks {r['mean_stocks']:.0f}", flush=True)

    print(f"Device: {device} | Validation days: {len(val)} | Stocks: {Y.shape[1]}")
    print("Checkpoints:", ", ".join(p.stem for p in checkpoints))
    print("Validation only. No test-data evaluation or training.\n")
    report("Training mean", np.broadcast_to(historical_mean, actual.shape))
    # Missing previous-day returns must not be treated as actual zeros.
    previous = np.where(previous_valid, previous, np.nan)
    report("Persistence", previous)
    report("Reversal", -previous)

    for path in checkpoints:
        config_path = path.with_suffix(".json")
        if not config_path.exists():
            print(f"Skipping {path.name}: missing architecture JSON.")
            continue
        config = json.loads(config_path.read_text())
        model = MarketForecaster(
            input_size=X.shape[1], output_size=Y.shape[1],
            hidden_sizes=config["hidden_sizes"], dropout=config["dropout"],
            batch_norm=config["batch_norm"], activation=config["activation"]
        )
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        del state
        model.to(device).eval()
        parts = []
        with torch.inference_mode():
            for start in range(0, len(val), batch_size):
                rows = val[start:start+batch_size]
                x = torch.from_numpy(X[rows]).to(device, dtype=torch.float32)
                parts.append(model(x).cpu().numpy())
        predictions = np.concatenate(parts, axis=0)
        report(path.stem, predictions)
        del model, predictions, parts

    # Matched means compare on the same eligible stock set. Pairwise
    # differences use only dates on which both IC values are defined.
    print("\nMATCHED DAILY RANK IC DIFFERENCES VS BASELINES")
    for key, (scores, n_stocks) in scores_by_name.items():
        if not key.startswith("trial_") or not key.endswith("(matched)"):
            continue
        for baseline in ("Training mean", "Persistence", "Reversal"):
            other, _ = scores_by_name[baseline + " (matched)"]
            r = summarize(key + " minus " + baseline, scores-other, n_stocks)
            summaries.append(r)
            print(f"{key} minus {baseline}: {r['mean_ic']:+.6f} "
                  f"95% CI [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}] "
                  f"| days {r['days']}")

    # A timestamped output directory keeps past evaluations intact.
    output = project_dir / "results" / search_name / ("rank_ic_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True)
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with (output / "daily_ic.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row_index", "model", "rank_ic", "stocks"])
        for key, (scores, n_stocks) in scores_by_name.items():
            for i, score, n in zip(val, scores, n_stocks):
                writer.writerow([int(i), key, score, int(n)])
    print(f"\nSaved results: {output}")


if __name__ == "__main__":
    main()
