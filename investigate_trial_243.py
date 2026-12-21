"""Replay the first 143 epochs of console TRIAL 243 (Optuna ID 242).
No study edits, no test evaluation. Needs your existing training.py and .npy data.
GPU replay is a new run and can differ from the original, even with the same seed.
"""
from datetime import datetime
from pathlib import Path
import csv
import json
import sys

import numpy as np
from scipy.stats import rankdata

DOCUMENTS = Path.home() / "OneDrive" / "Documents"
CHECK_AT = (25, 80, 143)
K = 15
CONFIG = dict(hidden_sizes=[2048], dropout=0.0, weight_decay=0.0, l1_lambda=1e-7,
              batch_norm=True, activation="ReLU", learning_rate=0.01, batch_size=500,
              huber_delta=0.05, scheduler_patience=100, scheduler_factor=0.5,
              min_learning_rate=1e-6)


def validation_scores(forecasts, actual, mask, k=K):
    """Daily Spearman IC and global rank gap on the same dates for all methods."""
    valid = np.asarray(mask, bool) & np.isfinite(actual)
    if not forecasts or any(p.shape != actual.shape or not np.isfinite(p).all()
                            for p in forecasts.values()):
        raise ValueError("Expected finite forecasts with the same shape as validation targets.")
    if not 0 < k < actual.shape[1]:
        raise ValueError("K must be positive and smaller than the stock count.")
    rng = np.random.default_rng(42)
    results = []
    for day, keep in enumerate(valid):
        n = int(keep.sum())
        if n <= k:
            continue
        # No future outcomes are used to choose picks. Use common random tie breaks.
        key = rng.random(len(keep))
        top = {name: np.lexsort((key, -p[day]))[:k] for name, p in forecasts.items()}
        if any(not keep[ix].all() for ix in top.values()):
            continue
        ranks = np.full(len(keep), np.nan)
        ranks[keep] = rankdata(-actual[day, keep], method="average")
        centered = ranks[keep] - (n + 1) / 2
        norm = np.linalg.norm(centered)
        row = []
        for name, p in forecasts.items():
            pred = rankdata(-p[day, keep], method="average") - (n + 1) / 2
            denom = norm * np.linalg.norm(pred)
            if not denom:
                break
            ic = np.dot(pred, centered) / denom
            gap = ranks[top[name]].mean() - (k + 1) / 2
            row.append(dict(day=day, method=name, rank_ic=ic, mean_gap=gap,
                            random_gap=(n-k)/2, n=n))
        if len(row) == len(forecasts):
            results.extend(row)
    if not results:
        raise ValueError("No comparable days. Check masks and constant predictions.")
    return results


def main():
    import torch
    from torch.utils.data import TensorDataset
    root = DOCUMENTS if (DOCUMENTS / "training.py").is_file() else Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    import training as t
    print(f"Training code: {t.__file__}")
    print(f"Device: {t.device} | New replay | No Optuna or test evaluation")
    if t.device.type == "cpu":
        print("Warning: CUDA is unavailable. A CPU replay may be slow.")
    def load(name):
        return np.load(t.data_dir / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    x, y, mask = load("X"), load("Y"), load("target_mask")
    train, val = load("train_indices"), load("val_indices")
    if (len(train), len(val), x.shape[1], y.shape[1]) != (7815, 753, 27832, 2783):
        raise ValueError("Dataset does not match the original trial dimensions.")
    if not (len(x) == len(y) and y.shape == mask.shape and train.min() >= 0
            and train.max() < val.min() and val.max() < len(y)
            and len(set(train)) == len(train) and len(set(val)) == len(val)):
        raise ValueError("Inconsistent training and validation rows.")
    def subset(rows):
        return TensorDataset(*(torch.as_tensor(a[rows], device=t.device, dtype=kind)
                               for a, kind in [(x, torch.float32), (y, torch.float32),
                                               (mask, torch.bool)]))
    tr, va = subset(train), subset(val)
    cfg = CONFIG
    t.reset_seed()
    size = cfg["batch_size"]
    shuffled = t.make_loader(tr, size, shuffle=True)
    train_eval = t.make_loader(tr, size)
    validation = t.make_loader(va, size)
    model = t.MarketForecaster(x.shape[1], y.shape[1], cfg["hidden_sizes"],
                               cfg["dropout"], cfg["batch_norm"], cfg["activation"]).to(t.device)
    count = sum(w.numel() for w in model.parameters())
    if count != 62708447:
        raise ValueError(f"Architecture mismatch, got {count} parameters.")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                            weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=cfg["scheduler_factor"],
        patience=cfg["scheduler_patience"], min_lr=cfg["min_learning_rate"])
    criterion = torch.nn.HuberLoss(delta=cfg["huber_delta"])
    out = t.project_dir / "results" / ("replay_0242_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    print(f"Results: {out}", flush=True)
    (out / "config.json").write_text(json.dumps(dict(**cfg, seed=t.seed, check_at=CHECK_AT),
                                                 indent=2), encoding="utf-8")
    # Reproduce the original baselines for the rank comparison.
    ty = y[train]
    known = mask[train].astype(bool) & np.isfinite(ty)
    totals = np.where(known, ty, 0).sum(axis=0, dtype=np.float64)
    counts = known.sum(axis=0)
    hist = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
    del known, ty
    actual = y[val]
    valid = mask[val].astype(bool)
    prev = y[val - 1]
    reversal = -np.where(mask[val-1].astype(bool) & np.isfinite(prev), prev, 0.0)
    forecasts = {"Training mean": np.broadcast_to(hist, actual.shape), "Reversal": reversal}
    zero = t.evaluate(None, validation, criterion)[0]
    print(f"Zero-return Huber {zero:.8f} | Always-up accuracy {(actual[valid]>0).mean():.2%}")
    records = []
    for epoch in range(1, max(CHECK_AT)+1):
        t.train_epoch(model, shuffled, opt, criterion, cfg["l1_lambda"])
        vh, mse, mae, acc = t.evaluate(model, validation, criterion)
        if not np.isfinite(vh):
            raise ValueError(f"Non-finite validation loss at epoch {epoch}.")
        scheduler.step(vh)
        records.append(dict(epoch=epoch, val_huber=vh, val_mse=mse, val_mae=mae, val_acc=acc))
        if epoch in CHECK_AT:
            th, _, _, ta = t.evaluate(model, train_eval, criterion)
            records[-1].update(train_huber=th, train_acc=ta)
            model.eval()
            with torch.inference_mode():
                forecasts[f"Epoch {epoch}"] = np.concatenate(
                    [model(batch).cpu().numpy() for batch, _, _ in validation])
            print(f"Epoch {epoch:3} | Train {ta:.2%} | Validation {acc:.2%} | Val Huber {vh:.8f}",
                  flush=True)
        elif epoch % 10 == 0:
            print(f"Epoch {epoch:3} | Val Huber {vh:.8f}", flush=True)
    # Keep this specific epoch even if its Huber loss did not set a record.
    torch.save(model.state_dict(), out / f"epoch_{epoch}.pth")
    print("Original epoch 143: train 63.15%, validation 46.87%, validation Huber 0.00042008.")
    print("If your replay differs, interpret it as a separate run of the same configuration.")
    daily = validation_scores(forecasts, actual, valid)
    for r in daily:
        r["row_index"] = int(val[r.pop("day")])
    for filename, rows in [("history.csv", records), ("daily.csv", daily)]:
        with (out / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
    shared = len(daily) // len(forecasts)
    print(f"\nShared validation days: {shared}/{len(val)} | K = {K}")
    print(f"Random mean gap: {np.mean([r['random_gap'] for r in daily]):.2f}")
    print("Method           Rank IC (higher)    Mean gap (lower)")
    for name in forecasts:
        rows = [r for r in daily if r["method"] == name]
        ic = np.mean([r["rank_ic"] for r in rows])
        gap = np.mean([r["mean_gap"] for r in rows])
        print(f"{name:<16} {ic:>14.6f} {gap:>19.2f}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
