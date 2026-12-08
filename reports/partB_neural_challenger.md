# Part B — Stage 3: Neural-Network Challenger (PyTorch)

Generated programmatically from the Stage 3 cancellation-risk PyTorch challenger pipeline.

<!-- NEURAL_TASK17_START -->
## 1. PyTorch Challenger Architecture, He Initialisation & Parameter Count

### Architecture & Initialisation
- **Data & dense preprocessing:** Uses the same training (`9,568` rows) and test (`2,392` rows) splits and Stage 2 leak-free preprocessing converted to dense `float32` arrays (`31` preprocessed input features).
- **Network topology (`nn.Module`):** Input (`64` units) $\rightarrow$ `BatchNorm1d(64)` $\rightarrow$ `ReLU` $\rightarrow$ Linear (`32` units) $\rightarrow$ `BatchNorm1d(32)` $\rightarrow$ `ReLU` $\rightarrow$ Linear (`1` output unit, raw logit with no `BatchNorm1d` and no `ReLU` after it).
- **Initialisation:** Linear layers (`fc1`, `fc2`, `out`) are initialised with He / Kaiming normal initialisation (`nn.init.kaiming_normal_(..., mode='fan_in', nonlinearity='relu')`) and zero biases; `BatchNorm1d` learnable scale (`weight`) and shift (`bias`) parameters are initialised to `1` and `0`.

### Parameter Count Verification
- **Exact match verified:** Formula total (**4,353**) equals `sum(p.numel() for p in model.parameters())` (**4,353**).

| Layer / Component | Type | Formula | Parameters |
|---|---|---|---:|
| `fc1` (`31 -> 64`) | `nn.Linear` | `31 * 64 + 64` | 2,048 |
| `bn1` (`64`) | `nn.BatchNorm1d` (gamma + beta) | `2 * 64` | 128 |
| `act1` | `nn.ReLU` | `0` | 0 |
| `fc2` (`64 -> 32`) | `nn.Linear` | `64 * 32 + 32` | 2,080 |
| `bn2` (`32`) | `nn.BatchNorm1d` (gamma + beta) | `2 * 32` | 64 |
| `act2` | `nn.ReLU` | `0` | 0 |
| `out` (`32 -> 1`) | `nn.Linear` (no BN/ReLU) | `32 * 1 + 1` | 33 |
| **Total** | **Formula vs. `model.parameters()`** | **Linear (`4,161`) + BN (`192`)** | **4,353** |
<!-- NEURAL_TASK17_END -->

<!-- NEURAL_TASK18_START -->
## 2. Weighted Binary Cross-Entropy Loss & Adam Optimiser

### Loss Function & Imbalance Weighting
- **Positive-class weighting:** Computed `pos_weight = n_neg / n_pos = 8,942 / 626 = 14.2843` from the training labels so false negatives on rare cancellations (`~6.54%` positive rate) carry higher gradient penalty.
- **Weighted BCE formulation:** Uses `nn.BCEWithLogitsLoss(pos_weight=...)` directly on raw output logits (mathematically equivalent to applying `sigmoid` followed by positive-weighted binary cross-entropy, while avoiding log-sigmoid numerical underflow); initial 64-row batch loss = `1.0360` on `cpu`.

### Optimiser Configuration
- **Optimiser:** `torch.optim.Adam` with learning rate `lr = 1e-03` and weight decay `weight_decay = 1e-04`.
<!-- NEURAL_TASK18_END -->

<!-- NEURAL_TASK19_START -->
## 3. Stratified Validation Split & Mini-Batch Training Loop

### Split, DataLoader & Five-Step Batch Loop
- **Stratified 80/20 split:** Held out **20%** of `train_imputed.csv` (`1,914` validation rows vs. `7,654` training rows) with `stratify=y_train` and `random_state=42`, while keeping `test_imputed.csv` (`2,392` rows) held out.
- **Training loop (`batch_size=256`, shuffled):** Uses `DataLoader(..., batch_size=256, shuffle=True)` over `25` epochs (`lr = 1e-03`), executing per batch: (1) `optimizer.zero_grad()`, (2) forward pass, (3) loss, (4) `loss.backward()`, and (5) `optimizer.step()`.
- **Gradient-disabled evaluation (`cpu`):** Validation and test evaluations run under `model.eval()` and `with torch.no_grad():`.

### Training & Validation Trajectory

| Epoch | Train Weighted BCE Loss | Val PR-AUC | Val ROC-AUC |
|---:|---:|---:|---:|
| 1 | 1.3226 | 0.1841 | 0.7299 |
| 6 | 1.0064 | 0.2908 | 0.7854 |
| 11 | 0.9204 | 0.3018 | 0.7820 |
| 16 | 0.8527 | 0.2995 | 0.7681 |
| 21 | 0.7936 | 0.2809 | 0.7537 |
| 25 | 0.7425 | 0.2684 | 0.7440 |

- **Final validation metrics:** PR-AUC = **0.2684**, ROC-AUC = **0.7440**.
- **Final held-out test metrics:** PR-AUC = **0.2367**, ROC-AUC = **0.7626**.
<!-- NEURAL_TASK19_END -->

<!-- NEURAL_TASK20_START -->
## 4. LR Scheduler, Early Stopping & Best-Checkpoint Reload Verification

### Scheduler, Early Stopping & Checkpoint Reload
- **Scheduler & early stopping:** Trained with `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` monitoring validation PR-AUC, early stopping with `patience = 8` and an epoch cap of `60` (`20` epochs run; best validation PR-AUC = **0.3045** at epoch **12**).
- **Checkpoint save & reload check:** Saved best weights to `models\cancel_mlp.pt` via `torch.save(...)`, loaded them into a freshly constructed `CancellationChallengerMLP`, and verified validation logits match within `1e-6` (max absolute difference = `0.00e+00`).
- **Best-checkpoint test performance:** Test PR-AUC = **0.2713**, Test ROC-AUC = **0.7851**.

### Per-Epoch Training Log

| Epoch | Train Loss | Val PR-AUC | Learning Rate (`optimizer.param_groups[0]['lr']`) |
|---:|---:|---:|---:|
| 1 | 1.3226 | 0.1841 | 0.001 |
| 2 | 1.1547 | 0.2284 | 0.001 |
| 3 | 1.0919 | 0.2550 | 0.001 |
| 4 | 1.0544 | 0.2719 | 0.001 |
| 5 | 1.0275 | 0.2826 | 0.001 |
| 6 | 1.0064 | 0.2908 | 0.001 |
| 7 | 0.9833 | 0.2982 | 0.001 |
| 8 | 0.9718 | 0.2922 | 0.001 |
| 9 | 0.9484 | 0.2968 | 0.001 |
| 10 | 0.9349 | 0.3013 | 0.001 |
| 11 | 0.9204 | 0.3018 | 0.001 |
| 12 | 0.9033 | 0.3045 | 0.001 |
| 13 | 0.8917 | 0.3040 | 0.001 |
| 14 | 0.8779 | 0.2993 | 0.001 |
| 15 | 0.8673 | 0.2984 | 0.001 |
| 16 | 0.8527 | 0.2995 | 0.001 |
| 17 | 0.8405 | 0.2992 | 0.0005 |
| 18 | 0.8345 | 0.2928 | 0.0005 |
| 19 | 0.8260 | 0.2965 | 0.0005 |
| 20 | 0.8198 | 0.2935 | 0.0005 |
<!-- NEURAL_TASK20_END -->

<!-- NEURAL_TASK21_START -->
## 5. Held-Out Test Comparison vs. Stage 2 & Serving Recommendation

### Held-Out Test Set Metrics at Non-Test Cost-Tuned Thresholds
- **Threshold rule compliance:** Stage 2 uses its training out-of-fold cost-minimizing threshold (`models/cancel_threshold.json`), while the PyTorch MLP selects its threshold strictly on the stratified 20% validation split (`0.05` to `0.95`, step `0.01`, `120 * FN + 15 * FP`) before a single evaluation on `test_imputed.csv`.

| Model | Threshold Selection Basis | Operating Threshold | Test PR-AUC | Test Recall | Test Precision | Test Cost (INR / 1,000 orders) | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---|---:|---:|---:|---:|---:|---|
| Best Stage 2 (`(a) LogisticRegression (default)`) | Training 5-fold OOF cost sweep | `0.11` | 0.3306 | 0.5541 | 0.2266 | 5374.16 | `[[1938, 297], [70, 87]]` |
| PyTorch MLP Challenger (`models/cancel_mlp.pt`) | Stratified 20% validation cost sweep (`5313.48` INR/1k val) | `0.71` | 0.2713 | 0.4650 | 0.2664 | 5474.50 | `[[2034, 201], [84, 73]]` |

### Serving Recommendation (90 words)
Serve the Stage 2 winning model (`(a) LogisticRegression (default)` in `models/cancel_pipeline.joblib`) rather than the PyTorch MLP challenger. On accuracy, Stage 2 delivers competitive or stronger test PR-AUC (0.3306 vs. 0.2713; recall 0.5541 vs. 0.4650, precision 0.2266 vs. 0.2664). On operating cost, Stage 2 achieves INR 5374.16 per 1,000 orders at its OOF-tuned threshold (0.11), beating or matching the MLP's INR 5474.50 per 1,000 orders without extra GPU/tensor runtime overhead. Finally, Stage 2 offers superior interpretability through transparent coefficients and SHAP/tree rules for operations teams auditing why confirmation calls are triggered.
<!-- NEURAL_TASK21_END -->
