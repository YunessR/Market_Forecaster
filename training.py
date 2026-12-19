from pathlib import Path
import csv
import json
import math
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, Subset


# ============================================================
# CONFIGURATION
# ============================================================

seed = 42
experiment_name = "mlp_reduced_01"
run_mode = "search"  # "manual" or "search"

data_dir = Path(r"C:\Users\amira\OneDrive\Pictures\Screenshots\MarketForecast\data_reduced")

# Architecture (manual training)
hidden_sizes = [1028, 256]
dropout = 0.25
batch_norm = True
activation = "ReLU"

# Regularization (manual training)
weight_decay = 0.0001
l1_lambda = 0.0

# Optimization (manual training)
learning_rate = 0.0005
batch_size = 18
huber_delta = 0.05

# Training (manual training)
max_epochs = 50000
patience = 200
scheduler_patience = 50
scheduler_factor = 0.5
min_learning_rate = 0.000001

# Final testing (manual training only)
evaluate_test = False


# ============================================================
# BAYESIAN SEARCH CONFIGURATION
# ============================================================

search_name = "mlp_bayesian_04"
search_hours = 124
startup_trials = 30
search_max_epochs = 500
search_patience = 60
search_scheduler_patience = 20
search_log_every = 10

# Adaptive epoch budget: base settings apply to reference_batch_size.
reference_batch_size = 100
epoch_cap = 10000

# Search space (inclusive endpoints)
depth_min = 1
depth_max = 16

width_min = 64
width_max = 2048
width_step = 64

dropout_min = 0.0
dropout_max = 0.4

weight_decay_min = 1e-7
weight_decay_max = 1e-2
weight_decay_options = [False, True]  # False gives exactly zero
l1_values = [0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]

# Ordered, roughly logarithmic candidates; avoid excess precision.
learning_rates = [
    0.00001, 0.00002, 0.00003, 0.00005, 0.00007,
    0.0001, 0.0002, 0.0003, 0.0005, 0.0007,
    0.001, 0.002, 0.003, 0.005, 0.007,
    0.01,
]

batch_sizes = [25, 50, 100, 200, 500, 1000, 7815]
batch_norm_options = [False, True]
activation_options = ["ReLU", "GELU", "SiLU", "LeakyReLU"]
shape_options = ["independent", "constant", "tapered", "expanding"]

# The GP samples a fixed number of width parameters. Only the first
# depth values are used; the selected shape may reorder or repeat them.
# Huber delta, scheduler_factor and min_learning_rate stay fixed.
# Use a new search_name after changing the search space, training
# configuration or dataset, so incompatible trials aren't mixed.


# ============================================================
# SETUP AND DATA
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

project_dir = Path(__file__).resolve().parent
checkpoint_dir = project_dir / "checkpoints"
results_dir = project_dir / "results"


def reset_seed():
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data():
    X = np.load(data_dir / "X.npy")
    Y = np.load(data_dir / "Y.npy")
    target_mask = np.load(data_dir / "target_mask.npy")

    train_indices = np.load(data_dir / "train_indices.npy")
    val_indices = np.load(data_dir / "val_indices.npy")
    test_indices = np.load(data_dir / "test_indices.npy")

    assert X.shape[0] == Y.shape[0]
    assert Y.shape == target_mask.shape

    print("Data loaded successfully.")
    print("X:", X.shape)
    print("Y:", Y.shape)

    # Transfer once and reuse across all trials.
    dataset = TensorDataset(
        torch.from_numpy(X).to(device=device, dtype=torch.float32),
        torch.from_numpy(Y).to(device=device, dtype=torch.float32),
        torch.from_numpy(target_mask).to(device=device, dtype=torch.bool),
    )

    data = {
        "input_size": X.shape[1],
        "output_size": Y.shape[1],
        "train": Subset(dataset, train_indices),
        "val": Subset(dataset, val_indices),
        "test": Subset(dataset, test_indices),
        "Y": Y,
        "target_mask": target_mask,
        "val_indices": val_indices,
        "test_indices": test_indices,
    }

    print("Training days:", len(data["train"]))
    print("Validation days:", len(data["val"]))
    print("Testing days:", len(data["test"]))

    return data


def make_loader(dataset, size, shuffle=False, drop_last=False):
    return DataLoader(
        dataset,
        batch_size=size,
        shuffle=shuffle,
        drop_last=drop_last,
        generator=torch.Generator().manual_seed(seed),
    )


# ============================================================
# MODEL ARCHITECTURE
# ============================================================

class MarketForecaster(nn.Module):

    def __init__(self, input_size, output_size, hidden_sizes,
                 dropout, batch_norm, activation="ReLU"):
        super().__init__()
        layers = []
        previous_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(previous_size, hidden_size))

            if batch_norm:
                layers.append(nn.BatchNorm1d(hidden_size))

            activation_class = {
                "ReLU": nn.ReLU,
                "GELU": nn.GELU,
                "SiLU": nn.SiLU,
                "LeakyReLU": nn.LeakyReLU,
            }[activation]
            layers.append(activation_class())

            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            previous_size = hidden_size

        layers.append(nn.Linear(previous_size, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def l1_penalty(model):
    total = 0.0
    count = 0

    for parameter in model.parameters():
        if parameter.ndim > 1:
            total += parameter.abs().sum()
            count += parameter.numel()

    return total / count


# ============================================================
# TRAINING AND EVALUATION
# ============================================================

def train_epoch(model, loader, optimizer, criterion, l1_lambda):
    model.train()
    total_huber = 0.0
    total_valid = 0

    for x, y, mask in loader:
        actual = y[mask]
        valid_count = actual.numel()

        # A batch containing no valid targets cannot supply a loss.
        if valid_count == 0:
            continue

        optimizer.zero_grad()
        predicted = model(x)[mask]
        huber = criterion(predicted, actual)

        loss = huber
        if l1_lambda > 0:
            loss = loss + l1_lambda * l1_penalty(model)

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss.")

        loss.backward()
        optimizer.step()

        total_huber += huber.item() * valid_count
        total_valid += valid_count

    if total_valid == 0:
        raise RuntimeError("No valid training targets.")

    return total_huber / total_valid


def evaluate(model, loader, criterion):
    if model is not None:
        model.eval()

    total_huber = 0.0
    total_squared_error = 0.0
    total_absolute_error = 0.0
    total_correct = 0
    total_valid = 0

    with torch.no_grad():
        for x, y, mask in loader:
            actual = y[mask]
            valid_count = actual.numel()

            if valid_count == 0:
                continue

            if model is None:
                predicted = torch.zeros_like(actual)
            else:
                predicted = model(x)[mask]

            errors = predicted - actual

            total_huber += criterion(predicted, actual).item() * valid_count
            total_squared_error += errors.square().sum().item()
            total_absolute_error += errors.abs().sum().item()
            total_correct += (
                torch.sign(predicted) == torch.sign(actual)
            ).sum().item()
            total_valid += valid_count

    if total_valid == 0:
        raise RuntimeError("No valid evaluation targets.")

    return (
        total_huber / total_valid,
        total_squared_error / total_valid,
        total_absolute_error / total_valid,
        total_correct / total_valid,
    )


def print_metrics(title, metrics):
    huber, mse, mae, accuracy = metrics
    print("\n" + title)
    print("Huber:", huber)
    print("MSE:", mse)
    print("MAE:", mae)
    print("Accuracy:", accuracy * 100)


def print_baselines(data, criterion):
    loader = make_loader(data["val"], 100)
    huber, mse, mae, _ = evaluate(None, loader, criterion)

    Y = data["Y"]
    mask = data["target_mask"]
    indices = data["val_indices"]
    targets = Y[indices]
    valid = mask[indices]

    print("\nVALIDATION BASELINES")
    print("Zero Huber:", huber)
    print("Zero MSE:", mse)
    print("Zero MAE:", mae)
    print("Always-up accuracy:", np.mean(targets[valid] > 0) * 100)
    print("Always-down accuracy:", np.mean(targets[valid] < 0) * 100)

    # Today's realized return as tomorrow's prediction.
    previous = Y[np.maximum(indices - 1, 0)]
    persistence_mask = (
        valid
        & mask[np.maximum(indices - 1, 0)]
        & (indices[:, None] > 0)
        & np.isfinite(previous)
    )

    if persistence_mask.any():
        actual = targets[persistence_mask]
        predicted = previous[persistence_mask]
        print("Persistence MSE:", np.mean((predicted - actual) ** 2))
        print("Persistence MAE:", np.mean(np.abs(predicted - actual)))
        print("Persistence accuracy:",
              np.mean(np.sign(predicted) == np.sign(actual)) * 100)


# ============================================================
# REUSABLE TRAINING FUNCTION
# ============================================================

def train_model(data, config, results_path, checkpoint_path=None,
                log_every=1, test=False, deadline=None):
    # Each trial starts from newly initialized weights and optimizer state.
    reset_seed()

    size = config["batch_size"]

    if size < 1:
        raise ValueError("batch_size must be positive.")

    if config["batch_norm"] and min(size, len(data["train"])) < 2:
        raise ValueError("Batch normalization requires batch size >= 2.")

    # BatchNorm cannot train on a batch of exactly one sample.
    # Only drop a last singleton batch, not all partial batches.
    drop_singleton = (
        config["batch_norm"] and len(data["train"]) % size == 1
    )

    train_loader = make_loader(
        data["train"], size, shuffle=True, drop_last=drop_singleton
    )
    train_eval_loader = make_loader(data["train"], size)
    val_loader = make_loader(data["val"], size)

    model = MarketForecaster(
        data["input_size"],
        data["output_size"],
        config["hidden_sizes"],
        config["dropout"],
        config["batch_norm"],
        config["activation"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config["scheduler_factor"],
        patience=config["scheduler_patience"],
        min_lr=config["min_learning_rate"],
    )

    criterion = nn.HuberLoss(delta=config["huber_delta"])

    print("Configuration:", config)
    print("Trainable parameters:", sum(p.numel() for p in model.parameters()))

    best_val_loss = float("inf")
    best_epoch = None
    best_state = None
    epochs_without_improvement = 0

    if config["max_epochs"] < 0:
        raise ValueError("max_epochs cannot be negative.")

    if config["max_epochs"] > 0:
        with results_path.open("w", newline="") as file:
            writer = None

            for epoch in range(1, config["max_epochs"] + 1):
                start_time = time.time()

                optimization_huber = train_epoch(
                    model, train_loader, optimizer, criterion,
                    config["l1_lambda"]
                )

                train_huber, train_mse, train_mae, train_accuracy = evaluate(
                    model, train_eval_loader, criterion
                )
                val_huber, val_mse, val_mae, val_accuracy = evaluate(
                    model, val_loader, criterion
                )

                if not math.isfinite(val_huber):
                    raise FloatingPointError("Non-finite validation loss.")

                scheduler.step(val_huber)
                elapsed = time.time() - start_time

                row = {
                    "epoch": epoch,
                    "optimization_huber": optimization_huber,
                    "train_huber": train_huber,
                    "train_mse": train_mse,
                    "train_mae": train_mae,
                    "train_accuracy": train_accuracy,
                    "val_huber": val_huber,
                    "val_mse": val_mse,
                    "val_mae": val_mae,
                    "val_accuracy": val_accuracy,
                    "time": elapsed,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                }

                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row.keys())
                    writer.writeheader()

                writer.writerow(row)
                file.flush()

                improved = val_huber < best_val_loss

                if improved:
                    best_val_loss = val_huber
                    best_epoch = epoch
                    epochs_without_improvement = 0

                    # Keep only this trial's best weights in memory.
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }

                    # Manual mode retains checkpoint-after-improvement behavior.
                    if checkpoint_path is not None:
                        torch.save(best_state, checkpoint_path)
                else:
                    epochs_without_improvement += 1

                if epoch == 1 or epoch % log_every == 0 or improved:
                    print(
                        f"Epoch {epoch}/{config['max_epochs']} | "
                        f"Train Huber: {train_huber:.8f} | "
                        f"Val Huber: {val_huber:.8f} | "
                        f"Train MSE: {train_mse:.8f} | "
                        f"Val MSE: {val_mse:.8f} | "
                        f"Train MAE: {train_mae:.8f} | "
                        f"Val MAE: {val_mae:.8f} | "
                        f"Train Acc: {train_accuracy * 100:.2f}% | "
                        f"Val Acc: {val_accuracy * 100:.2f}% | "
                        f"LR: {optimizer.param_groups[0]['lr']:.8g} | "
                        f"Time: {elapsed:.2f}s",
                        flush=True,
                    )

                if deadline is not None and time.monotonic() >= deadline:
                    print("Search time limit reached; retaining the best epoch.")
                    break

                if epochs_without_improvement >= config["patience"]:
                    print("Early stopping triggered.")
                    break

        model.load_state_dict(best_state)

    else:
        # Manual max_epochs = 0 loads the existing checkpoint.
        if checkpoint_path is None:
            raise ValueError("A checkpoint is required for evaluation only.")

        best_state = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        model.load_state_dict(best_state)

    train_metrics = evaluate(model, train_eval_loader, criterion)
    val_metrics = evaluate(model, val_loader, criterion)

    print("\nBEST MODEL RESULTS")
    print("Best epoch:", best_epoch if best_epoch is not None else "Loaded checkpoint")
    print_metrics("TRAINING", train_metrics)
    print_metrics("VALIDATION", val_metrics)

    if test:
        test_loader = make_loader(data["test"], size)
        print_metrics("TEST RESULTS", evaluate(model, test_loader, criterion))

        targets = data["Y"][data["test_indices"]]
        valid = data["target_mask"][data["test_indices"]]
        print("Always-up test accuracy:", np.mean(targets[valid] > 0) * 100)
        print("Always-down test accuracy:", np.mean(targets[valid] < 0) * 100)

    return {
        "val_loss": val_metrics[0],
        "val_metrics": val_metrics,
        "train_metrics": train_metrics,
        "best_epoch": best_epoch,
        "state": best_state,
    }


# ============================================================
# MANUAL TRAINING
# ============================================================

def manual_config():
    return {
        "hidden_sizes": hidden_sizes.copy(),
        "dropout": dropout,
        "batch_norm": batch_norm,
        "activation": activation,
        "weight_decay": weight_decay,
        "l1_lambda": l1_lambda,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "huber_delta": huber_delta,
        "max_epochs": max_epochs,
        "patience": patience,
        "scheduler_patience": scheduler_patience,
        "scheduler_factor": scheduler_factor,
        "min_learning_rate": min_learning_rate,
    }


def run_manual(data):
    checkpoint_path = checkpoint_dir / (experiment_name + ".pth")
    results_path = results_dir / (experiment_name + ".csv")

    train_model(
        data,
        manual_config(),
        results_path,
        checkpoint_path=checkpoint_path,
        test=evaluate_test,
    )

    print("\nModel:", checkpoint_path)
    if max_epochs > 0:
        print("Saved history:", results_path)


# ============================================================
# BAYESIAN OPTIMIZATION
# ============================================================

def suggest_architecture(trial):
    depth = trial.suggest_int("depth", depth_min, depth_max)
    shape = trial.suggest_categorical("architecture_shape", shape_options)

    # All dimensions exist in every trial so GPSampler can model them.
    widths = [
        trial.suggest_int(f"width_{i}", width_min, width_max, step=width_step)
        for i in range(depth_max)
    ][:depth]

    if shape == "constant":
        widths = [widths[0]] * depth
    elif shape == "tapered":
        widths = sorted(widths, reverse=True)
    elif shape == "expanding":
        widths = sorted(widths)

    return widths


def run_search(data):
    import optuna

    if search_max_epochs < 1:
        raise ValueError("search_max_epochs must be positive.")
    if search_hours <= 0:
        raise ValueError("search_hours must be positive.")
    if reference_batch_size < 1 or epoch_cap < 1:
        raise ValueError("reference_batch_size and epoch_cap must be positive.")

    if evaluate_test:
        print("Test evaluation is disabled during hyperparameter search.")

    search_checkpoints = checkpoint_dir / search_name
    search_results = results_dir / search_name
    search_checkpoints.mkdir(exist_ok=True)
    search_results.mkdir(exist_ok=True)

    # SQLite preserves completed trials across process restarts.
    database = search_results / "study.db"

    study = optuna.create_study(
        study_name=search_name,
        storage="sqlite:///" + database.as_posix(),
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.GPSampler(
            seed=seed,
            n_startup_trials=startup_trials,
        ),
    )

    fixed_config = manual_config()
    fixed_config.update({
        "max_epochs": search_max_epochs,
        "patience": search_patience,
        "scheduler_patience": search_scheduler_patience,
    })

    # Settings that are replaced by the search need not match on resume.
    for key in ("hidden_sizes", "dropout", "weight_decay",
                "learning_rate", "batch_size", "batch_norm",
                "activation", "l1_lambda"):
        del fixed_config[key]

    signature = {
        "fixed_config": fixed_config,
        "seed": seed,
        "startup_trials": startup_trials,
        "adaptive_epoch_budget": {
            "reference_batch_size": reference_batch_size,
            "epoch_cap": epoch_cap,
        },
        "data_dir": str(data_dir),
        "input_size": data["input_size"],
        "output_size": data["output_size"],
        "split_sizes": [len(data[key]) for key in ("train", "val", "test")],
        "depth": [depth_min, depth_max],
        "width": [width_min, width_max, width_step],
        "dropout": [dropout_min, dropout_max],
        "weight_decay": [weight_decay_min, weight_decay_max],
        "weight_decay_options": weight_decay_options,
        "l1_values": l1_values,
        "learning_rates": learning_rates,
        "batch_sizes": batch_sizes,
        "batch_norm_options": batch_norm_options,
        "activation_options": activation_options,
        "shape_options": shape_options,
        "sampler": "GPSampler",
    }

    previous_signature = study.user_attrs.get("configuration")

    if previous_signature is None:
        study.set_user_attr("configuration", signature)
    elif previous_signature != signature:
        raise ValueError(
            "Search settings have changed. Choose a new search_name "
            "at the top of the script."
        )

    def objective(trial):
        widths = suggest_architecture(trial)

        use_weight_decay = trial.suggest_categorical(
            "use_weight_decay", weight_decay_options
        )
        # Sample even if disabled, keeping the GP's parameter space fixed.
        positive_weight_decay = trial.suggest_float(
            "positive_weight_decay", weight_decay_min, weight_decay_max, log=True
        )

        config = fixed_config.copy()
        config.update({
            "hidden_sizes": widths,
            "dropout": trial.suggest_float("dropout", dropout_min, dropout_max),
            "weight_decay": positive_weight_decay if use_weight_decay else 0.0,
            "l1_lambda": trial.suggest_categorical("l1_lambda", l1_values),
            "batch_norm": trial.suggest_categorical("batch_norm", batch_norm_options),
            "activation": trial.suggest_categorical("activation", activation_options),
            "learning_rate": learning_rates[
                trial.suggest_int("learning_rate_index", 0, len(learning_rates) - 1)
            ],
            "batch_size": trial.suggest_categorical("batch_size", batch_sizes),
        })

        # Scale epochs and both patience settings with batch size.
        scale = min(
            config["batch_size"] / reference_batch_size,
            epoch_cap / search_max_epochs,
        )
        config["max_epochs"] = max(1, round(search_max_epochs * scale))
        config["patience"] = max(1, round(search_patience * scale))
        config["scheduler_patience"] = max(
            1, round(search_scheduler_patience * scale)
        )

        if time.monotonic() >= deadline:
            raise optuna.TrialPruned("Search time limit reached before training.")

        trial.set_user_attr("training_config", config)
        trial_name = f"trial_{trial.number:04d}"

        print(f"\n{'=' * 60}\nTRIAL {trial.number + 1}\n{'=' * 60}")

        result = train_model(
            data,
            config,
            search_results / (trial_name + ".csv"),
            log_every=search_log_every,
            test=False,
            deadline=deadline,
        )

        val_loss = result["val_loss"]
        trial.set_user_attr("best_epoch", result["best_epoch"])
        trial.set_user_attr("val_accuracy", result["val_metrics"][3])

        # Save only new study-wide best models. Keep earlier record breakers
        # as distinct checkpoints; never overwrite manual model weights.
        try:
            previous_best = study.best_value
        except ValueError:
            previous_best = float("inf")

        if val_loss < previous_best:
            checkpoint_path = search_checkpoints / (trial_name + ".pth")
            torch.save(result["state"], checkpoint_path)
            trial.set_user_attr("checkpoint", str(checkpoint_path))

            settings_path = search_checkpoints / (trial_name + ".json")
            settings_path.write_text(json.dumps(config, indent=4))
            print("NEW BEST CHECKPOINT:", checkpoint_path)

        return val_loss

    # Save the experiment summary after each completed or failed trial.
    def save_summary(current_study, trial):
        current_study.trials_dataframe().to_csv(
            search_results / "trials.csv", index=False
        )

    from optuna.trial import TrialState

    print("Existing trials:", len(study.trials))
    print("Search time budget (hours):", search_hours)

    # No fixed trial count. A fresh invocation receives search_hours
    # more hours, continuing from the persisted study.
    timeout = search_hours * 60 * 60
    deadline = time.monotonic() + timeout

    try:
        study.optimize(
            objective,
            timeout=timeout,
            callbacks=[save_summary],
            catch=(FloatingPointError, torch.cuda.OutOfMemoryError),
            n_jobs=1,
            gc_after_trial=True,
        )
    except KeyboardInterrupt:
        print("\nSearch interrupted. Showing completed trials.")

    study.trials_dataframe().to_csv(
        search_results / "trials.csv", index=False
    )

    if not any(t.state == TrialState.COMPLETE for t in study.trials):
        print("No successful trials yet.")
        return

    best = study.best_trial

    print("\nBEST SEARCH RESULTS")
    print("Trial:", best.number + 1)
    print("Best validation Huber:", best.value)
    print("Best epoch:", best.user_attrs.get("best_epoch"))
    print("Best hyperparameters:", best.params)
    print("Full configuration:", best.user_attrs["training_config"])
    print("Best checkpoint:", best.user_attrs.get("checkpoint"))
    print("Study history:", search_results / "trials.csv")
    print("Study database:", database)


# ============================================================
# ENTRY POINT
# ============================================================

def main():
    if run_mode not in ("manual", "search"):
        raise ValueError('run_mode must be "manual" or "search".')

    if run_mode == "search":
        try:
            import optuna
            import scipy
        except ImportError as error:
            raise SystemExit(
                "Install search dependencies: python -m pip install optuna scipy"
            ) from error

    checkpoint_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    print("Device:", device)
    reset_seed()
    data = load_data()

    print_baselines(data, nn.HuberLoss(delta=huber_delta))

    if run_mode == "manual":
        run_manual(data)
    else:
        run_search(data)


if __name__ == "__main__":
    main()
