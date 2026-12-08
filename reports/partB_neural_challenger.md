# Part B — Stage 3: PyTorch Neural-Network Challenger

## 1. Architecture & Parameter Verification

- **Architecture:** Input (`31` preprocessed features) $\rightarrow$ `Linear(31, 64)` $\rightarrow$ `BatchNorm1d(64)` $\rightarrow$ `ReLU` $\rightarrow$ `Linear(64, 32)` $\rightarrow$ `BatchNorm1d(32)` $\rightarrow$ `ReLU` $\rightarrow$ `Linear(32, 1)` (no BatchNorm or ReLU on output), with He (`kaiming_normal_`) initialization.
- **Parameter Count Check:** Formula $(31\times 64 + 64) + (2\times 64) + (64\times 32 + 32) + (2\times 32) + (32\times 1 + 1) = 4353$ equals `sum(p.numel() for p in model.parameters())` (`4353`).
- **Checkpoint Verification:** Reloaded `models/cancel_mlp.pt` into a fresh `CancelMLP` instance; max absolute validation logit difference = `0.00e+00` (< `1e-6`).

## 2. Training Log (Early Stopping Patience = 8 on Validation PR-AUC)

Training stopped after epoch **17**; best weights restored from epoch **9** (validation PR-AUC = **`0.2680`**, validation cost-optimal threshold = **`0.71`**).

| Epoch | Train Loss (Weighted BCE) | Validation PR-AUC | Learning Rate |
| :---: | ---: | ---: | ---: |
| 1 | 1.3415 | 0.1761 | 0.001000 |
| 2 | 1.1695 | 0.2053 | 0.001000 |
| 3 | 1.1112 | 0.2363 | 0.001000 |
| 4 | 1.0723 | 0.2472 | 0.001000 |
| 5 | 1.0432 | 0.2508 | 0.001000 |
| 6 | 1.0217 | 0.2562 | 0.001000 |
| 7 | 1.0024 | 0.2618 | 0.001000 |
| 8 | 0.9823 | 0.2582 | 0.001000 |
| 9 | 0.9669 | 0.2680 | 0.001000 |
| 10 | 0.9537 | 0.2642 | 0.001000 |
| 11 | 0.9421 | 0.2599 | 0.001000 |
| 12 | 0.9240 | 0.2594 | 0.001000 |
| 13 | 0.9114 | 0.2560 | 0.001000 |
| 14 | 0.8925 | 0.2554 | 0.000500 |
| 15 | 0.8824 | 0.2522 | 0.000500 |
| 16 | 0.8757 | 0.2548 | 0.000500 |
| 17 | 0.8720 | 0.2529 | 0.000500 |

## 3. Test-Set Comparison: Stage 2 Champion vs. Neural Challenger

| Model | Threshold (Chosen on Train/Val) | Test PR-AUC | Test Recall | Test Precision | Test Cost (INR / 1,000 orders) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **Stage 2 Champion (`(a) LogisticRegression (default)`)** | `0.10` | **0.3341** | 0.5796 | 0.2102 | **`5455.69`** |
| **Stage 3 Challenger (`CancelMLP`)** | `0.71` | 0.3088 | 0.4841 | 0.2714 | `5342.81` |

## 4. Production Recommendation

We recommend serving the **Stage 2 Champion (`(a) LogisticRegression (default)`)** rather than the `CancelMLP` neural challenger. On the held-out test set, the Stage 2 model delivers higher PR-AUC (`0.3341` vs. `0.3088`) and lower operating cost (`INR 5455.69` vs. `INR 5342.81` per 1,000 orders). Tabular order features with linear/additive risk drivers favor regularised linear and tree models over small MLPs, which tend to overfit noisy interactions on ~7,600 training rows. Furthermore, the Stage 2 pipeline provides transparent per-order feature attributions for operations staff and lighter CPU inference without PyTorch runtime overhead.
