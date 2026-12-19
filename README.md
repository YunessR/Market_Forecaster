# Market-Wide Stock Return Forecaster

A machine learning research project investigating whether historical market data and relationships between publicly traded equities can be used to forecast next-day stock returns.

Unlike an independent model for each stock, this project uses a multi-output neural network that processes features from across the market and produces a return estimate for each stock in its modeled universe.

**Status:** Active development and experimentation. Predictive performance is being evaluated against simple statistical baselines.

## Data

- Over 5,200 U.S. equities collected from NASDAQ, NYSE, and NYSE American listings.
- More than 60 years of available daily historical OHLCV data for the longest-listed securities, collected through Yahoo Finance.
- Approximately 23 million observed daily returns in the historical dataset before final modeling filters.
- The current reduced modeling universe contains 2,783 stocks with at least one valid training-period target.

The data pipeline filters non-equity instruments, downloads historical prices in batches, consolidates the data into Parquet files, and checks for missing values, inconsistent prices, and suspicious extreme returns. Missing target observations are excluded from the loss rather than treated as zero returns.

## Feature Engineering

The model uses ten stock-level features:

| Feature | Description |
| --- | --- |
| Daily return | Close-to-close log return |
| Intraday return | Movement between the opening and closing prices |
| Overnight return | Log return from the previous close to the current open |
| Daily range | Intraday price range relative to price |
| Relative volume | Trading volume relative to its recent history |
| Volume | Log-transformed trading volume |
| Volatility | Rolling return volatility |
| Momentum | Rolling cumulative return signal |
| Close location | Position of the closing price within the day's range |
| Return rank | Relative performance across stocks on the same date |

Two additional market-wide features capture aggregate daily returns and market breadth.

Feature normalization uses statistics calculated from the training period. Missing standardized input features are filled with zero.

## Model Architecture

The current model is a configurable multilayer perceptron (MLP) implemented in PyTorch. It takes a market-wide feature vector from a single trading day and estimates the next trading day's log return for every stock in the modeled universe.

```mermaid
flowchart TD
    A["Historical OHLCV data"] --> B["Data cleaning and feature engineering"]
    B --> C["Market-wide input vector"]
    C --> D["Configurable MLP"]
    D --> E["2,783 next-day log return predictions"]
    E --> F["Masked Huber loss"]
    G["Observed next-day returns"] --> F
```

For the current reduced dataset:

- Input dimension: 27,832 features (2,783 stocks × 10 stock features + 2 market features).
- Output dimension: 2,783 predictions.
- Optimizer: AdamW.
- Loss: masked Huber loss with delta = 0.05.
- Training: GPU-accelerated when CUDA is available, with early stopping and learning-rate reduction on validation plateaus.

The model is a fixed-universe, daily-input MLP, not a recurrent network or a live forecasting service.

## Automated Hyperparameter Optimization

The training script supports manual configuration and automated Bayesian optimization using Optuna's Gaussian process sampler. The optimizer learns from previous trials and proposes new configurations to minimize validation Huber loss.

| Hyperparameter | Search space |
| --- | --- |
| Hidden layers | 1–16 |
| Hidden-layer width | 64–2,048 in increments of 64 |
| Architecture shape | Independent widths, constant, tapered, expanding |
| Activation | ReLU, GELU, SiLU, LeakyReLU |
| Dropout | 0–0.4 |
| Batch normalization | Enabled or disabled |
| Learning rate | 1e-5–1e-2 |
| AdamW weight decay | Zero or 1e-7–1e-2 |
| L1 regularization | Zero or discrete strengths from 1e-8 to 1e-3 |
| Batch size | 25, 50, 100, 200, 500, 1,000, 7,815 |

The current search is configured for a ten-hour budget, starting with 30 random trials. Trials train new models from scratch, and completed experiment history is persisted in SQLite so the search can continue after a restart. Per-epoch metrics and checkpoints for new best-performing trials are saved automatically.

## Evaluation

Data is partitioned chronologically rather than randomly:

| Partition | Date range | Trading days in current run |
| --- | --- | ---: |
| Training | 1985–2015 | 7,815 |
| Validation | 2016–2018 | 753 |
| Testing | 2019 onward | 1,989 |

Boundary observations are excluded where necessary to prevent next-day targets from crossing partitions.

Evaluation metrics include Huber loss, mean squared error, mean absolute error, and directional accuracy. Baselines include zero-return forecasts, always-up and always-down forecasts, and persistence of the previous day's return.

Early experiments have shown limited improvement over simple baselines. Architecture optimization is ongoing; no reliable out-of-sample predictive advantage or trading profitability has been established. Repeated tuning on the validation period also requires a subsequent independent evaluation.

## Repository Structure

| File | Description |
| --- | --- |
| `Market_Forecaster.ipynb` | Security selection, batch downloads, data cleaning, and initial feature construction |
| `Model_Deployment.ipynb` | Feature normalization, target construction, chronological splits, dataset preparation, and initial modeling experiments |
| `training.py` | Reusable training and evaluation functions, configurable MLP, and Bayesian hyperparameter search |

The notebooks are working research notebooks and currently contain experimental cells and local paths. Generated datasets, serialized notebook sessions, model weights, and training logs are not included.

## Getting Started

Install the main dependencies:

```bash
python -m pip install numpy pandas yfinance pyarrow dill jupyter torch optuna scipy
```

For GPU training, use a PyTorch build compatible with your NVIDIA driver and CUDA environment.

1. Run the data collection and feature construction notebook, adjusting local paths as needed.
2. Run the dataset preparation notebook. It uses the locally generated serialized session from the first notebook.
3. Prepare the reduced dataset if reproducing the current 2,783-stock experiment: retain securities with valid training targets and select the corresponding columns from each stock-feature block. The original notebook exports the full universe; the reduced dataset was prepared separately.
4. Set `data_dir` near the top of the training script to the directory containing `X.npy`, `Y.npy`, `target_mask.npy`, `train_indices.npy`, `val_indices.npy`, and `test_indices.npy`.
5. Set `run_mode = "manual"` for a single configuration or `run_mode = "search"` for automated optimization.

```bash
python training.py
```

The current project is a research prototype, and end-to-end reproducibility is still being improved.

## Limitations and Future Work

- **Survivorship bias:** The historical universe is constructed from a contemporary exchange-listing snapshot, so delisted securities are underrepresented.
- **Data integrity:** Historical prices from free data providers can contain corporate-action adjustment errors and other anomalies.
- **Market regime changes:** Relationships learned from earlier periods may not remain stable in later periods.
- **Model scope:** The fixed output universe does not directly support previously unseen stocks or other markets.
- **Future work:** Investigate richer temporal and cross-stock architectures, additional market features, robust chronological evaluation, and transaction-cost-aware backtesting.

## Technologies

Python · PyTorch · CUDA · NumPy · Pandas · PyArrow · Yahoo Finance · Optuna · SciPy · SQLite · Jupyter

---

This project is intended for machine learning research and educational experimentation.
