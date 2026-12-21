# Stock Market Forecaster

Can a neural network use what happened across the market today to predict which stocks will outperform tomorrow?

I built a **multi-output neural network in PyTorch** that forecasts next-day log returns for **2,783 U.S. stocks** in one forward pass. The idea is that a 5% drop in one airline might carry different information depending on whether the rest of the industry fell with it.

**Key finding.** Across eight checkpoints from a search of 200+ Optuna trials, three different models led on forecast error, overall ranking, and top-15 selection. A simple rule that ranked today's biggest losers first beat all eight on both ranking measures.

## What the model sees

The pipeline filters Nasdaq Trader listings for Nasdaq, NYSE, and NYSE American. It downloads adjusted prices and trading volume from Yahoo Finance in batches of 100 tickers, stores the batches in Parquet, and checks for missing data, inconsistent prices, and extreme returns around stock splits.

The dataset spans **1962–2026** and contains roughly **23 million observed daily returns**. Individual stocks have different listing histories. Of 5,225 stocks in the cleaned dataset, 2,442 had no observed training targets, leaving 2,783 with at least one.

| Input | Features |
| --- | --- |
| Returns | Close-to-close log return, intraday return, overnight log return |
| Price and volume | Intraday range, closing position within the range, log volume, log-transformed relative volume |
| Recent history | 20-day volatility and 20-day momentum |
| Relative performance | Each stock's daily return percentile |
| Market context | Median log return and fraction of stocks with positive returns |

Each row contains **10 features per stock × 2,783 stocks + 2 market indicators = 27,832 inputs**. Rolling features carry recent history into each row. This gives the network 7,815 training examples at the market level, each with up to 2,783 observed targets.

```mermaid
flowchart LR
    A["27,832 inputs on day t"] --> B["Fully connected network"]
    B --> C["2,783 forecasts for day t+1"]
    C --> D["Masked Huber loss"]
    E["Observed returns on day t+1"] --> D
```

For stock *i*, the target is `log(adjusted_close[i, t+1] / adjusted_close[i, t])`. The network has a fixed output position for each ticker. It can learn relationships across stocks, but a trained checkpoint cannot directly forecast a new ticker outside that list.

## Validation results

Optuna minimized validation Huber loss, a measure of the distance between predicted and actual returns. I then compared rankings across **753 validation days** in the `mlp_bayesian_04` study. The table shows the three leading checkpoints and three baselines.

| Method | Mean daily rank IC ↑ | Top-15 mean rank ↓ | Top-15 mean gap ↓ | Beat rest ↑ |
| --- | ---: | ---: | ---: | ---: |
| One-day reversal | **0.050692** | **1,208.89** | **1,200.89** | **56.62%** |
| Training mean | 0.026790 | 1,384.33 | 1,376.33 | 50.28% |
| Persistence | −0.050692 | 1,680.61 | 1,672.61 | 39.57% |
| `trial_0145` · highest model rank IC | 0.029046 | 1,380.04 | 1,372.04 | 50.43% |
| `trial_0007` · lowest model top-15 gap | 0.026568 | 1,378.06 | 1,370.06 | 50.50% |
| `trial_0212` · lowest validation Huber loss | 0.028243 | 1,381.83 | 1,373.83 | 50.37% |

**Reversal** ranks today's worst performers first. **Persistence** ranks today's best performers first. **Training mean** gives each stock a fixed score equal to its average return over the training period.

- **Rank IC** is the Spearman correlation between predicted and realized stock rankings on a given day, averaged across days. A perfect ordering scores 1.
- **Top-15 mean rank** asks where the model's 15 highest picks actually finished among all stocks the next day. Rank 1 is best. Random selection averages 1,392 in a universe of 2,783.
- **Mean gap** averages actual rank minus predicted rank for those picks. A stock picked second that finishes 50th contributes 48. At K = 15, mean gap equals mean rank minus 8.
- **Beat rest** compares every selected stock with every unselected stock, awarding one point for a higher return and half a point for a tie. Reversal earned 56.62% of the available points. A stock can win a comparison even when both stocks lose money.

### What changed with training

**Forecast error.** Predicting zero for every return produced a validation Huber loss of 0.000357306. The best observed checkpoint reached 0.000357252, a relative reduction of about **0.015%**.

**Ranking.** The strongest model by rank IC beat the training mean by 0.002255 but trailed reversal by 0.021646. The approximate 95% Newey–West interval for the model-minus-reversal difference was [−0.030924, −0.012369]. The calculation pairs scores by trading day and uses 20 lags. It does not account for repeated model selection on the same validation period.

**Overfitting.** In a separate replay of a network with one 2,048-unit hidden layer, training directional accuracy rose from 50.98% at epoch 25 to 63.15% at epoch 143. Validation accuracy moved from 46.65% to 46.87%. Always predicting a positive return scored 47.37%. Directional accuracy counts exact sign matches, including zero.

## Training and model selection

| Split | Feature dates | Market snapshots |
| --- | --- | ---: |
| Training | 1985–2015 | 7,815 |
| Validation | 2016–2018 | 753 |
| Test | 2019 onward | 1,989 |

The preparation notebook drops the last training and validation rows to keep next-day labels inside each split. It standardizes features using training-period statistics, fills missing standardized inputs with zero, and uses a Boolean mask to exclude missing targets from the loss.

[Training code](training.py) builds a configurable multilayer perceptron (MLP) with a linear output layer. It uses AdamW, Huber loss with `delta = 0.05`, early stopping, and learning-rate reductions when validation loss stalls. When CUDA is available, the script transfers the dataset to the GPU once and reuses it across trials.

<details>
<summary>Optuna search settings</summary>

The Gaussian process sampler starts with 30 random trials. Each trial trains a fresh model and minimizes validation Huber loss.

| Parameter | Search space |
| --- | --- |
| Hidden layers | 1–16 |
| Units per layer | 64–2,048 in steps of 64 |
| Width pattern | Independent, constant, tapered, expanding |
| Activation | ReLU, GELU, SiLU, LeakyReLU |
| Dropout and batch normalization | 0–0.4 and on/off |
| Learning rate | 16 discrete values from 0.00001 to 0.01 |
| Regularization | Optional AdamW weight decay and L1 penalty |
| Batch size in days | 25, 50, 100, 200, 500, 1,000, 7,815 |

Larger batches produce fewer weight updates per epoch. The search scales the epoch limit and patience with batch size, starting from 500 epochs at 100 days per batch and capping the budget at 10,000 epochs.

</details>

## Run locally

The repository contains the code and research notebooks. You will need to generate the data and checkpoints locally. The notebooks contain exploratory cells and machine-specific paths. A fresh download can change the ticker list and results.

```bash
git clone https://github.com/YunessR/Market_Forecaster.git
cd Market_Forecaster
python -m pip install -r requirements.txt
python -m jupyter notebook
```

The dependency list is unpinned because the original environment versions are not recorded. For CUDA training, install a PyTorch build compatible with your GPU and driver. Only load `session.pkl` files you created or trust; dill deserialization can execute code.

### 1. Prepare the data

1. Open [Market_Forecaster.ipynb](Market_Forecaster.ipynb) from the repository root. Review the ticker-specific cells before running it. After dropping `PPCB`, run the overnight-return calculation without the later assignment to `overnight_returns.loc["2025-01-29", "PPCB"]`. It can recreate the removed column and break feature alignment.
2. Run the download, cleaning, and feature cells through `dill.dump_session("session.pkl")`. Rerunning the batch loop downloads the entire history again and overwrites the batch files.
3. In [Model_Deployment.ipynb](Model_Deployment.ipynb), point `dill.load_session` to the session you created. Confirm every feature's dates and tickers match the targets. Use the final log-return target and the `training_coverage > 0` export to create `data_reduced/`. The earlier 252-observation filter is a separate experiment.

### 2. Train a model

The default configuration allows **up to 124 hours of search per launch**. For a short first run, change these settings near the top of [training.py](training.py) before running it.

```python
data_dir = Path(__file__).resolve().parent / "data_reduced"
run_mode = "manual"
experiment_name = "smoke_test"
hidden_sizes = [64]
batch_size = 100
max_epochs = 2
evaluate_test = False
```

```bash
python training.py
```

The manual run writes `checkpoints/smoke_test.pth` and `results/smoke_test.csv`. For Bayesian search, switch to `run_mode = "search"`, set `search_hours` to your budget, and run the same command. Search uses its own epoch settings.

SQLite stores completed trials in `results/<search_name>/study.db`. Restarting with the same study and configuration continues the search with a fresh time budget. Use a new study name when changing the dataset or search space. Each new study-wide best gets a paired `.pth` checkpoint and `.json` configuration under `checkpoints/<search_name>/`.

### 3. Evaluate search checkpoints

The ranking scripts read the paired search files. A standalone manual checkpoint will not appear in their results. Match `search_name` in [eval_rank.py](eval_rank.py) and `STUDY` in [evaluate_top15.py](evaluate_top15.py) to the training study. Set `PROJECT` in the latter to `Path(__file__).resolve().parent` to use this checkout.

```bash
python eval_rank.py
python evaluate_top15.py
```

Both scripts write timestamped results under `results/<search_name>/`. The first saves daily rank correlations and paired baseline comparisons. The second evaluates ten values of K from 1 to 1,000 and saves CSVs plus `beat_rest.svg`. Check the day counts because a missing realized return for a selected stock can exclude that day at a given K.

[Investigate trial 243](investigate_trial_243.py) separately retrains the overfitting example. It expects the original dataset dimensions. Set `DOCUMENTS` to the repository directory before running it. The console numbers trials from 1, while Optuna and checkpoint filenames start at 0.

## Limitations and next experiment

The stock list comes from a recent exchange snapshot, so it misses many historical delistings. Corporate actions and thin trading can also distort daily returns. Repeated tuning can overfit the validation period. The reported ranking results are exploratory, and the evaluation does not simulate trades, spreads, or transaction costs.

I plan to compare three models on the same stocks and dates across successive validation windows.

1. **Market-wide MLP** — the current model, with one output per ticker.
2. **Shared MLP** — one network applied to each stock's features and market context, with one forecast per stock.
3. **Hybrid** — a shared stock model combined with a network that processes the full market.

A separate evaluation will check whether the shared model generalizes to tickers absent from training.
