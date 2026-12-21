"""Score saved models on validation only. No changes to training or Optuna.
The rank universe is the model's output columns, not every listed US stock.
Y[t] is the next-day return. Y[t-1] is known at prediction time.

summary.csv averages each K over days shared by all models at that K.
matched_summary.csv and beat_rest.svg use the same days across models and K.
daily.csv retains each scored day and marks rows used in the chart.
Days with unobserved selected returns are skipped; check coverage for bias.
Beat Rest is the fraction of selected/unselected pairs won, counting ties as half.
It measures relative ranking, not returns or profits.
"""
from pathlib import Path
from datetime import datetime
import csv
import json
import sys

import numpy as np
from scipy.stats import rankdata

# Settings
K_VALUES = [1, 5, 10, 15, 25, 50, 100, 200, 500, 1000]
STUDY = "mlp_bayesian_04"
DEVICE = "cpu"  # Leave the GPU free for training.
BATCH = 128
PROJECT = Path.home() / "OneDrive" / "Documents"
SEED = 42


def score_day(scores, ranks, n, tie_key, ks):
    """Sort forecasts once. Each smaller portfolio is a prefix of the same list."""
    if not np.isfinite(scores).all():
        raise ValueError("Missing or infinite model score.")
    # Rank all predictions before checking which outcomes are observed.
    picks = np.lexsort((tie_key, -scores))[:max(ks)]
    actual = ranks[picks]
    gap = actual - np.arange(1, len(picks) + 1)
    signed = np.cumsum(gap)
    absolute = np.cumsum(np.abs(gap))
    for k in ks:
        # A missing pick invalidates this K and all larger K. Never substitute
        # the next stock using information that wasn't known on selection day.
        if n <= k or not np.isfinite(signed[k - 1]):
            break
        u = float(signed[k - 1])
        yield k, dict(mean_rank=u / k + (k + 1) / 2, mean_gap=u / k,
                      rank_mae=absolute[k - 1] / k, U=u,
                      beat_rest_pct=100 * (1 - u / (k * (n - k))),
                      random_mean_rank=(n + 1) / 2, ranked_stocks=n)


def evaluate(models, actual, mask, val, ks):
    """One inference pass per model and one global outcome ranking per day."""
    ks = sorted(set(ks))
    keys = np.random.default_rng(SEED).random(actual.shape)
    valid = mask.astype(bool) & np.isfinite(actual)
    counts = valid.sum(axis=1)
    ranks = np.full(actual.shape, np.nan)
    for day, observed in enumerate(valid):
        ranks[day, observed] = rankdata(-actual[day, observed], method="average")

    rows = {k: {} for k in ks}
    for label, predictions in models:
        if predictions.shape != actual.shape:
            raise ValueError(f"{label} has the wrong prediction shape.")
        for k in ks:
            rows[k][label] = {}
        for day, index in enumerate(val):
            for k, metrics in score_day(predictions[day], ranks[day], int(counts[day]),
                                        keys[day], ks):
                rows[k][label][int(index)] = metrics

    # Preserve the original top-15 comparison even if top-1000 has missing picks.
    shared = {k: set.intersection(*(set(d) for d in rows[k].values())) for k in ks}
    usable = [k for k in ks if shared[k]]
    if not usable:
        raise ValueError("No shared scorable days. Check the target mask and missing picks.")
    common = set.intersection(*(shared[k] for k in usable))
    daily, summary, matched = [], [], []
    for k in ks:
        if not shared[k]:
            print(f"Skipping K={k}: no shared days with all selected returns observed.")
            continue
        for label, data in rows[k].items():
            daily.extend(dict(model=label, k=k, row_index=i, in_chart=int(i in common),
                              **data[i]) for i in sorted(shared[k]))
            for dates, table in [(shared[k], summary), (common, matched)]:
                subset = [data[i] for i in sorted(dates)]
                means = {key: float(np.mean([r[key] for r in subset])) for key in subset[0]}
                table.append(dict(model=label, k=k, days=len(subset), **means))
    return summary, daily, matched


def print_table(rows):
    ks = sorted({r["k"] for r in rows})
    by_name = {}
    for r in rows:
        by_name.setdefault(r["model"], {})[r["k"]] = r["beat_rest_pct"]
    print(f"\nBeat Rest (%) | {rows[0]['days']} shared days | random selection = 50%")
    print(f"{'Model / K':<16}" + "".join(f"{k:>8}" for k in ks))
    for name, curve in by_name.items():
        print(f"{name:<16}" + "".join(f"{curve[k]:8.2f}" for k in ks))


def save_chart(rows, out):
    """Standalone SVG opens in a browser. No extra plotting packages required."""
    from html import escape
    ks = sorted({r["k"] for r in rows})
    series = {}
    for r in rows:
        series.setdefault(r["model"], {})[r["k"]] = r["beat_rest_pct"]
    # A common vertical scale makes the models directly comparable.
    values = [r["beat_rest_pct"] for r in rows] + [50.0]
    step = next(s for s in (0.25, 0.5, 1, 2, 5, 10, 20) if max(values)-min(values) <= 6*s)
    low = max(0, np.floor(min(values)/step - 0.15) * step)
    high = min(100, np.ceil(max(values)/step + 0.15) * step)
    w, h = 1100, 150 + ((len(series)+1)//2)*258 + 45
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
           '<rect width="100%" height="100%" fill="#f4f7fb"/>',
           '<g font-family="Segoe UI, Arial, sans-serif">']
    def text(x, y, label, size=13, fill="#41576d", anchor="start", weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{fill}" text-anchor="{anchor}">{escape(str(label))}</text>')
    def line(x1, y1, x2, y2, color, dashed=False):
        dash = ' stroke-dasharray="5 4"' if dashed else ''
        svg.append(f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{color}"{dash}/>')
    text(32, 46, "How often do the top picks beat the rest?", 29, "#102945", weight=700)
    text(32, 79, f"Mean daily win rate across {rows[0]['days']} shared validation days. Each pick is compared with every unselected stock. Ties count half.", 15)
    text(32, 115, "Selected model or baseline", 15, "#006b76", weight=600)
    text(294, 115, "Reversal benchmark", 15, "#b55713", weight=600)
    text(530, 115, "Dashed line = random selection (50%)", 15)
    names = sorted(series, key=lambda name: not name.startswith("trial_"))
    for i, name in enumerate(names):
        x0, y0 = 28+530*(i%2), 138+258*(i//2)
        svg.append(f'<rect x="{x0}" y="{y0}" width="514" height="242" rx="10" fill="white"/>')
        text(x0+18, y0+30, name, 18, "#102945", weight=600)
        def y(value):
            return y0+201-(value-low)*148/(high-low)
        xs = np.linspace(x0+66, x0+486, len(ks)) if len(ks)>1 else [x0+276]
        for tick in np.arange(low, high+step/2, step):
            line(x0+60, y(tick), x0+491, y(tick), "#dfE7ee")
            text(x0+51, y(tick)+4, f"{tick:g}%", 12, anchor="end")
        line(x0+60, y(50), x0+491, y(50), "#65798f", True)
        for x, k in zip(xs, ks):
            text(x, y0+226, k, 12, anchor="middle")
        for label in dict.fromkeys(["Reversal", name]):
            if label not in series:
                continue
            color = "#b55713" if label=="Reversal" else "#006b76"
            points = [(x, y(series[label][k])) for x, k in zip(xs, ks)]
            path = " ".join(f"{x:.1f},{v:.1f}" for x,v in points)
            svg.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.4"/>')
            for x, v in points:
                svg.append(f'<circle cx="{x}" cy="{v}" r="3.5" fill="{color}"/>')
    text(32, h-25, "Horizontal axis: number of stocks selected (K), equally spaced by tested setting. Higher percentages are better.", 14)
    svg.append("</g></svg>")
    (out / "beat_rest.svg").write_text("\n".join(svg), encoding="utf-8")


def checkpoint_predictions(paths, x, val, outputs, net):
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for path in paths:
        settings = path.with_suffix(".json")
        if not settings.exists():
            print(f"Skipping {path.name}, missing configuration. Retry after saving finishes.")
            continue
        cfg = json.loads(settings.read_text(encoding="utf-8"))
        print(f"Scoring {path.stem} ...", flush=True)
        model = net(input_size=x.shape[1], output_size=outputs,
                    hidden_sizes=cfg["hidden_sizes"], dropout=cfg["dropout"],
                    batch_norm=cfg["batch_norm"], activation=cfg["activation"])
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.to(DEVICE).eval()
        parts = []
        with torch.inference_mode():
            for start in range(0, len(val), BATCH):
                batch = torch.as_tensor(x[val[start:start+BATCH]], dtype=torch.float32, device=DEVICE)
                parts.append(model(batch).cpu().numpy())
        del model
        yield path.stem, np.concatenate(parts)


def main():
    root = PROJECT if (PROJECT / "training.py").is_file() else Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    from training import MarketForecaster, data_dir, project_dir
    paths = sorted((project_dir / "checkpoints" / STUDY).glob("trial_*.pth"))
    if not paths:
        raise FileNotFoundError(f"No saved models in {project_dir / 'checkpoints' / STUDY}")
    def load(name):
        return np.load(data_dir / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    x, y, mask = load("X"), load("Y"), load("target_mask")
    train, val = load("train_indices"), np.sort(load("val_indices"))
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or mask.shape != y.shape:
        raise ValueError("Input, target, or mask shapes disagree.")
    ks = sorted(set(K_VALUES))
    if not ks or any(type(k) is not int or k < 1 or k >= y.shape[1] for k in ks):
        raise ValueError("Each K must be a positive integer smaller than the stock count.")
    if not (len(train) and len(val) and 0 <= train.min()
            and train.max() < val.min() and val.max() < len(y) and len(set(val)) == len(val)):
        raise ValueError("Check K and training/validation indices.")
    print(f"Validation only | {len(val)} days | {y.shape[1]} stocks | K = {ks} | {DEVICE}")
    # Training-only per-stock averages. No future outcomes are used for selection.
    totals = np.zeros(y.shape[1])
    counts = np.zeros(y.shape[1], dtype=int)
    for start in range(0, len(train), 256):
        ix = train[start:start+256]
        values = y[ix]
        known = mask[ix].astype(bool) & np.isfinite(values)
        totals += np.where(known, values, 0).sum(axis=0, dtype=np.float64)
        counts += known.sum(axis=0)
    mean = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
    prev = y[val - 1]
    # Give missing baseline inputs a neutral score of zero, keeping all outputs eligible.
    prev = np.where(mask[val - 1].astype(bool) & np.isfinite(prev), prev, 0.0)
    def forecasts():
        yield "Training mean", np.broadcast_to(mean, prev.shape)
        yield "Persistence", prev
        yield "Reversal", -prev
        yield from checkpoint_predictions(paths, x, val, y.shape[1], MarketForecaster)
    summary, days, matched = evaluate(forecasts(), y[val], mask[val], val, ks)
    if not any(r["model"].startswith("trial_") for r in summary):
        raise RuntimeError("No complete checkpoint and JSON pairs were found.")
    out = project_dir / "results" / STUDY / f"top_k_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    for name, rows in [("summary", summary), ("daily", days), ("matched_summary", matched)]:
        with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("Shared validation days at each K:", {r["k"]: r["days"] for r in summary})
    if matched[0]["days"] != len(val):
        print("Missing returns reduced coverage. Check day counts before drawing conclusions.")
    print_table(matched)
    top15 = sorted((r for r in summary if r["k"] == 15), key=lambda r: r["mean_rank"])
    if top15:
        print(f"\nTop 15 | {top15[0]['days']} days | Expected random rank: {top15[0]['random_mean_rank']:.2f}")
        print(f"{'Model':<18} {'Mean rank':>11} {'Mean gap':>11} {'Abs error':>11} {'Beat rest':>11}")
        for r in top15:
            print(f"{r['model']:<18} {r['mean_rank']:>11.2f} {r['mean_gap']:>11.2f} "
                  f"{r['rank_mae']:>11.2f} {r['beat_rest_pct']:>10.2f}%")
    save_chart(matched, out)
    print("Chart:", out / "beat_rest.svg")
    print("CSV files:", out)


if __name__ == "__main__":
    main()
