import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch.optim as optim
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset




PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from features import build_features, compute_restaurant_freq_counts, make_feature_transformer  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
NEURAL_REPORT_PATH = REPORTS_DIR / "partB_neural_challenger.md"

TARGET_COL = "cancelled"
NEURAL_REPORT_HEADER = (
    "# Part B — Stage 3: Neural-Network Challenger (PyTorch)\n\n"
    "Generated programmatically from the Stage 3 cancellation-risk PyTorch challenger pipeline.\n\n"
)

TASK17_START = "<!-- NEURAL_TASK17_START -->"
TASK17_END = "<!-- NEURAL_TASK17_END -->"

TASK18_START = "<!-- NEURAL_TASK18_START -->"
TASK18_END = "<!-- NEURAL_TASK18_END -->"

TASK19_START = "<!-- NEURAL_TASK19_START -->"
TASK19_END = "<!-- NEURAL_TASK19_END -->"

def _is_categorical_series(series: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(series)
    )


def _encode_binary_target(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int).to_numpy()
    if pd.api.types.is_numeric_dtype(series):
        return (series.to_numpy(dtype=float) > 0).astype(int)
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.isin({"1", "true", "yes", "y"}).astype(int).to_numpy()


def _build_stage2_leakfree_preprocessor(engineered_sample_df: pd.DataFrame) -> ColumnTransformer:
    """Same leak-free preprocessing setup from Stage 2 (converted to dense arrays downstream)."""
    excluded_cols = {
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "cancelled",
        "prep_time_min",
        "delivery_time_min",
        "refund_issued",
    }
    feature_cols = [c for c in engineered_sample_df.columns if c not in excluded_cols]
    cat_cols = [c for c in feature_cols if _is_categorical_series(engineered_sample_df[c])]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def _to_dense_float32(X_proc) -> np.ndarray:
    arr = X_proc.toarray() if hasattr(X_proc, "toarray") else np.asarray(X_proc)
    return np.asarray(arr, dtype=np.float32)


def update_neural_report_block(
    start_marker: str,
    end_marker: str,
    body: str,
    report_path: Path = NEURAL_REPORT_PATH,
    header: str = NEURAL_REPORT_HEADER,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    existing = report_path.read_text(encoding="utf-8") if report_path.exists() else ""

    block = f"{start_marker}\n{body.rstrip()}\n{end_marker}"
    start = existing.find(start_marker)
    end = existing.find(end_marker)

    if start >= 0 and end > start:
        updated = existing[:start] + block + existing[end + len(end_marker) :]
    elif existing.strip():
        updated = existing.rstrip() + "\n\n" + block + "\n"
    else:
        updated = header.rstrip() + "\n\n" + block + "\n"

    report_path.write_text(updated, encoding="utf-8")


class CancellationChallengerMLP(nn.Module):
    """MLP challenger: Linear(d_in->64)->BN->ReLU -> Linear(64->32)->BN->ReLU -> Linear(32->1)."""

    def __init__(self, in_features: int, hidden1: int = 64, hidden2: int = 32):
        super().__init__()
        self.in_features = int(in_features)
        self.hidden1 = int(hidden1)
        self.hidden2 = int(hidden2)

        self.fc1 = nn.Linear(self.in_features, self.hidden1)
        self.bn1 = nn.BatchNorm1d(self.hidden1)
        self.act1 = nn.ReLU()

        self.fc2 = nn.Linear(self.hidden1, self.hidden2)
        self.bn2 = nn.BatchNorm1d(self.hidden2)
        self.act2 = nn.ReLU()

        self.out = nn.Linear(self.hidden2, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.fc1(x)))
        x = self.act2(self.bn2(self.fc2(x)))
        return self.out(x)


def compute_formula_param_count(in_features: int, hidden1: int = 64, hidden2: int = 32) -> dict[str, int]:
    """Compute parameter count analytically from linear (in*out + out) and BN (2*num_features) terms."""
    fc1_params = in_features * hidden1 + hidden1
    bn1_params = 2 * hidden1  # scale (gamma) + shift (beta)
    fc2_params = hidden1 * hidden2 + hidden2
    bn2_params = 2 * hidden2  # scale (gamma) + shift (beta)
    out_params = hidden2 * 1 + 1

    linear_total = fc1_params + fc2_params + out_params
    bn_total = bn1_params + bn2_params
    formula_total = linear_total + bn_total

    return {
        "fc1_params": fc1_params,
        "bn1_params": bn1_params,
        "fc2_params": fc2_params,
        "bn2_params": bn2_params,
        "out_params": out_params,
        "linear_total": linear_total,
        "bn_total": bn_total,
        "formula_total": formula_total,
    }


def run_task17(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, object]:
    """Fit Stage 2 leak-free preprocessing, instantiate PyTorch MLP with He init, and verify params."""
    torch.manual_seed(42)
    np.random.seed(42)

    freq_counts = compute_restaurant_freq_counts(train_df)
    feat_tr = make_feature_transformer(freq_counts)
    train_feat = feat_tr.transform(train_df)
    test_feat = feat_tr.transform(test_df)

    prep = _build_stage2_leakfree_preprocessor(train_feat)
    X_train_dense = _to_dense_float32(prep.fit_transform(train_feat))
    X_test_dense = _to_dense_float32(prep.transform(test_feat))

    in_features = int(X_train_dense.shape[1])
    model = CancellationChallengerMLP(in_features=in_features, hidden1=64, hidden2=32)

    formula_breakdown = compute_formula_param_count(in_features=in_features, hidden1=64, hidden2=32)
    formula_total = int(formula_breakdown["formula_total"])
    numel_total = int(sum(p.numel() for p in model.parameters()))

    assert formula_total == numel_total, (
        f"Parameter count mismatch: formula={formula_total} vs numel={numel_total}"
    )

    print(
        f"Stage 3 Task 17 complete | in_features={in_features} | "
        f"formula_total={formula_total} (linear={formula_breakdown['linear_total']}, "
        f"bn={formula_breakdown['bn_total']}) == sum(p.numel())={numel_total}"
    )

    return {
        "in_features": in_features,
        "n_train": int(X_train_dense.shape[0]),
        "n_test": int(X_test_dense.shape[0]),
        "formula_breakdown": formula_breakdown,
        "formula_total": formula_total,
        "numel_total": numel_total,
        "model_repr": repr(model),
    }


def render_task17_md(res: dict[str, object]) -> str:
    b: dict[str, int] = res["formula_breakdown"]  # type: ignore[assignment]
    in_feat = int(res["in_features"])
    f_tot = int(res["formula_total"])
    n_tot = int(res["numel_total"])

    breakdown_table = "\n".join([
        "| Layer / Component | Type | Formula | Parameters |",
        "|---|---|---|---:|",
        f"| `fc1` (`{in_feat} -> 64`) | `nn.Linear` | `{in_feat} * 64 + 64` | {b['fc1_params']:,} |",
        "| `bn1` (`64`) | `nn.BatchNorm1d` (gamma + beta) | `2 * 64` | 128 |",
        "| `act1` | `nn.ReLU` | `0` | 0 |",
        "| `fc2` (`64 -> 32`) | `nn.Linear` | `64 * 32 + 32` | 2,080 |",
        "| `bn2` (`32`) | `nn.BatchNorm1d` (gamma + beta) | `2 * 32` | 64 |",
        "| `act2` | `nn.ReLU` | `0` | 0 |",
        "| `out` (`32 -> 1`) | `nn.Linear` (no BN/ReLU) | `32 * 1 + 1` | 33 |",
        f"| **Total** | **Formula vs. `model.parameters()`** | **Linear (`{b['linear_total']:,}`) + BN (`{b['bn_total']:,}`)** | **{f_tot:,}** |",
    ])

    return "\n".join([
        "## 1. PyTorch Challenger Architecture, He Initialisation & Parameter Count",
        "",
        "### Architecture & Initialisation",
        f"- **Data & dense preprocessing:** Uses the same training (`{int(res['n_train']):,}` rows) and test (`{int(res['n_test']):,}` rows) splits and Stage 2 leak-free preprocessing converted to dense `float32` arrays (`{in_feat}` preprocessed input features).",
        "- **Network topology (`nn.Module`):** Input (`64` units) $\\rightarrow$ `BatchNorm1d(64)` $\\rightarrow$ `ReLU` $\\rightarrow$ Linear (`32` units) $\\rightarrow$ `BatchNorm1d(32)` $\\rightarrow$ `ReLU` $\\rightarrow$ Linear (`1` output unit, raw logit with no `BatchNorm1d` and no `ReLU` after it).",
        "- **Initialisation:** Linear layers (`fc1`, `fc2`, `out`) are initialised with He / Kaiming normal initialisation (`nn.init.kaiming_normal_(..., mode='fan_in', nonlinearity='relu')`) and zero biases; `BatchNorm1d` learnable scale (`weight`) and shift (`bias`) parameters are initialised to `1` and `0`.",
        "",
        "### Parameter Count Verification",
        f"- **Exact match verified:** Formula total (**{f_tot:,}**) equals `sum(p.numel() for p in model.parameters())` (**{n_tot:,}**).",
        "",
        breakdown_table,
    ])


def compute_pos_weight_value(y_train: np.ndarray) -> float:
    """Compute positive-class weight n_neg / n_pos from binary {0, 1} training labels."""
    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    if n_pos <= 0:
        raise ValueError("Training set must contain at least one positive sample to compute pos_weight.")
    return float(n_neg / n_pos)


def build_weighted_bce_and_adam(
    model: nn.Module,
    y_train: np.ndarray,
    device: torch.device,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> tuple[nn.BCEWithLogitsLoss, torch.optim.Optimizer, float]:
    """Create pos_weight BCEWithLogitsLoss (equivalent to weighted BCE on logits) and Adam."""
    pos_weight_val = compute_pos_weight_value(y_train)
    pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    return criterion, optimizer, pos_weight_val


def run_task18(
    train_df: pd.DataFrame,
    device: torch.device | None = None,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> dict[str, object]:
    """Configure positive-weighted BCE loss and Adam optimiser and run a one-batch sanity check."""
    torch.manual_seed(42)
    np.random.seed(42)

    target_device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_train = _encode_binary_target(train_df[TARGET_COL])

    freq_counts = compute_restaurant_freq_counts(train_df)
    feat_tr = make_feature_transformer(freq_counts)
    train_feat = feat_tr.transform(train_df)

    prep = _build_stage2_leakfree_preprocessor(train_feat)
    X_train_dense = _to_dense_float32(prep.fit_transform(train_feat))
    in_features = int(X_train_dense.shape[1])

    model = CancellationChallengerMLP(in_features=in_features, hidden1=64, hidden2=32).to(target_device)
    criterion, optimizer, pos_weight_val = build_weighted_bce_and_adam(
        model=model,
        y_train=y_train,
        device=target_device,
        lr=lr,
        weight_decay=weight_decay,
    )

    # Single-batch forward + loss + backward smoke check without mutating final training weights later
    batch_x = torch.from_numpy(X_train_dense[:64]).to(target_device)
    batch_y = torch.from_numpy(y_train[:64].astype(np.float32)).unsqueeze(1).to(target_device)

    model.train()
    optimizer.zero_grad()
    logits = model(batch_x)
    loss = criterion(logits, batch_y)
    loss.backward()

    loss_val = float(loss.detach().cpu().item())
    assert np.isfinite(loss_val), f"Non-finite initial loss: {loss_val}"

    print(
        f"Stage 3 Task 18 complete | device={target_device} | "
        f"pos_weight={pos_weight_val:.4f} (n_neg={int(np.sum(y_train == 0))}, n_pos={int(np.sum(y_train == 1))}) | "
        f"optimizer=Adam(lr={lr}, weight_decay={weight_decay}) | sample_loss={loss_val:.4f}"
    )

    return {
        "device": str(target_device),
        "n_neg": int(np.sum(y_train == 0)),
        "n_pos": int(np.sum(y_train == 1)),
        "pos_weight": pos_weight_val,
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "sample_loss": loss_val,
    }


def render_task18_md(res: dict[str, object]) -> str:
    return "\n".join([
        "## 2. Weighted Binary Cross-Entropy Loss & Adam Optimiser",
        "",
        "### Loss Function & Imbalance Weighting",
        f"- **Positive-class weighting:** Computed `pos_weight = n_neg / n_pos = {int(res['n_neg']):,} / {int(res['n_pos']):,} = {float(res['pos_weight']):.4f}` from the training labels so false negatives on rare cancellations (`~6.54%` positive rate) carry higher gradient penalty.",
        f"- **Weighted BCE formulation:** Uses `nn.BCEWithLogitsLoss(pos_weight=...)` directly on raw output logits (mathematically equivalent to applying `sigmoid` followed by positive-weighted binary cross-entropy, while avoiding log-sigmoid numerical underflow); initial 64-row batch loss = `{float(res['sample_loss']):.4f}` on `{res['device']}`.",
        "",
        "### Optimiser Configuration",
        f"- **Optimiser:** `torch.optim.Adam` with learning rate `lr = {float(res['lr']):.0e}` and weight decay `weight_decay = {float(res['weight_decay']):.0e}`.",
    ])


def _predict_logits_and_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate model with gradient tracking disabled; return (logits, probabilities)."""
    model.eval()
    all_logits: list[np.ndarray] = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            logits = model(xb).squeeze(-1)
            all_logits.append(logits.detach().cpu().numpy())

    logits_arr = np.concatenate(all_logits, axis=0) if all_logits else np.empty(0, dtype=np.float32)
    probs_arr = 1.0 / (1.0 + np.exp(-np.clip(logits_arr, -50.0, 50.0)))
    return logits_arr, probs_arr


def run_task19(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> dict[str, object]:
    """Hold out 20% stratified validation split (seed 42), train with 5-step batch loop, and evaluate."""
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    y_full_train = _encode_binary_target(train_df[TARGET_COL])
    y_test = _encode_binary_target(test_df[TARGET_COL])

    freq_counts = compute_restaurant_freq_counts(train_df)
    feat_tr = make_feature_transformer(freq_counts)
    train_feat = feat_tr.transform(train_df)
    test_feat = feat_tr.transform(test_df)

    prep = _build_stage2_leakfree_preprocessor(train_feat)
    X_full_train_dense = _to_dense_float32(prep.fit_transform(train_feat))
    X_test_dense = _to_dense_float32(prep.transform(test_feat))

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_full_train_dense,
        y_full_train,
        test_size=0.20,
        stratify=y_full_train,
        random_state=42,
    )

    train_ds = TensorDataset(
        torch.from_numpy(np.asarray(X_tr, dtype=np.float32)),
        torch.from_numpy(np.asarray(y_tr, dtype=np.float32)),
    )
    val_ds = TensorDataset(
        torch.from_numpy(np.asarray(X_val, dtype=np.float32)),
        torch.from_numpy(np.asarray(y_val, dtype=np.float32)),
    )
    test_ds = TensorDataset(
        torch.from_numpy(np.asarray(X_test_dense, dtype=np.float32)),
        torch.from_numpy(np.asarray(y_test, dtype=np.float32)),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    in_features = int(X_tr.shape[1])
    model = CancellationChallengerMLP(in_features=in_features, hidden1=64, hidden2=32).to(device)
    criterion, optimizer, pos_weight_val = build_weighted_bce_and_adam(
        model=model,
        y_train=y_tr,
        device=device,
        lr=lr,
        weight_decay=weight_decay,
    )

    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            # 1. Zero the gradients
            optimizer.zero_grad()
            # 2. Forward pass
            logits = model(xb).squeeze(-1)
            # 3. Loss
            loss = criterion(logits, yb)
            # 4. Backward pass
            loss.backward()
            # 5. Optimiser step
            optimizer.step()

            batch_len = int(yb.shape[0])
            running_loss += float(loss.item()) * batch_len
            n_seen += batch_len

        train_loss = running_loss / max(n_seen, 1)
        _, val_probs = _predict_logits_and_probs(model, val_loader, device)
        val_pr_auc = float(average_precision_score(y_val, val_probs))
        val_roc_auc = float(roc_auc_score(y_val, val_probs))

        history.append({
            "epoch": float(epoch),
            "train_loss": train_loss,
            "val_pr_auc": val_pr_auc,
            "val_roc_auc": val_roc_auc,
        })

    _, final_val_probs = _predict_logits_and_probs(model, val_loader, device)
    _, final_test_probs = _predict_logits_and_probs(model, test_loader, device)

    final_val_pr_auc = float(average_precision_score(y_val, final_val_probs))
    final_val_roc_auc = float(roc_auc_score(y_val, final_val_probs))
    final_test_pr_auc = float(average_precision_score(y_test, final_test_probs))
    final_test_roc_auc = float(roc_auc_score(y_test, final_test_probs))

    print(
        f"Stage 3 Task 19 complete | device={device} | "
        f"split=({len(y_tr)} train / {len(y_val)} val / {len(y_test)} test) | "
        f"batch_size={batch_size}, epochs={epochs}, pos_weight={pos_weight_val:.4f} | "
        f"Val PR-AUC={final_val_pr_auc:.4f}, Val ROC-AUC={final_val_roc_auc:.4f} | "
        f"Test PR-AUC={final_test_pr_auc:.4f}, Test ROC-AUC={final_test_roc_auc:.4f}"
    )

    return {
        "device": str(device),
        "n_train_sub": int(len(y_tr)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "batch_size": int(batch_size),
        "epochs": int(epochs),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "pos_weight": pos_weight_val,
        "final_train_loss": float(history[-1]["train_loss"]),
        "final_val_pr_auc": final_val_pr_auc,
        "final_val_roc_auc": final_val_roc_auc,
        "final_test_pr_auc": final_test_pr_auc,
        "final_test_roc_auc": final_test_roc_auc,
        "history": history,
    }


def render_task19_md(res: dict[str, object]) -> str:
    hist: list[dict[str, float]] = res["history"]  # type: ignore[assignment]
    sampled_epochs = hist[:: max(1, len(hist) // 5)]
    if hist and hist[-1] not in sampled_epochs:
        sampled_epochs.append(hist[-1])

    epoch_table = "\n".join([
        "| Epoch | Train Weighted BCE Loss | Val PR-AUC | Val ROC-AUC |",
        "|---:|---:|---:|---:|",
        *[
            f"| {int(row['epoch'])} | {float(row['train_loss']):.4f} | "
            f"{float(row['val_pr_auc']):.4f} | {float(row['val_roc_auc']):.4f} |"
            for row in sampled_epochs
        ],
    ])

    return "\n".join([
        "## 3. Stratified Validation Split & Mini-Batch Training Loop",
        "",
        "### Split, DataLoader & Five-Step Batch Loop",
        f"- **Stratified 80/20 split:** Held out **20%** of `train_imputed.csv` (`{int(res['n_val']):,}` validation rows vs. `{int(res['n_train_sub']):,}` training rows) with `stratify=y_train` and `random_state=42`, while keeping `test_imputed.csv` (`{int(res['n_test']):,}` rows) held out.",
        f"- **Training loop (`batch_size={int(res['batch_size'])}`, shuffled):** Uses `DataLoader(..., batch_size=256, shuffle=True)` over `{int(res['epochs'])}` epochs (`lr = {float(res['lr']):.0e}`, `pos_weight = {float(res['pos_weight']):.4f}`), executing per batch: (1) `optimizer.zero_grad()`, (2) forward pass, (3) loss, (4) `loss.backward()`, and (5) `optimizer.step()`.",
        f"- **Gradient-disabled evaluation (`{res['device']}`):** Validation and test evaluations run under `model.eval()` and `with torch.no_grad():`.",
        "",
        "### Training & Validation Trajectory",
        "",
        epoch_table,
        "",
        f"- **Final validation metrics:** PR-AUC = **{float(res['final_val_pr_auc']):.4f}**, ROC-AUC = **{float(res['final_val_roc_auc']):.4f}**.",
        f"- **Final held-out test metrics:** PR-AUC = **{float(res['final_test_pr_auc']):.4f}**, ROC-AUC = **{float(res['final_test_roc_auc']):.4f}**.",
    ])


def render_task19_md(res: dict[str, object]) -> str:
    hist: list[dict[str, float]] = res["history"]  # type: ignore[assignment]
    sampled_epochs = hist[:: max(1, len(hist) // 5)]
    if hist and hist[-1] not in sampled_epochs:
        sampled_epochs.append(hist[-1])

    epoch_table = "\n".join([
        "| Epoch | Train Weighted BCE Loss | Val PR-AUC | Val ROC-AUC |",
        "|---:|---:|---:|---:|",
        *[
            f"| {int(row['epoch'])} | {float(row['train_loss']):.4f} | "
            f"{float(row['val_pr_auc']):.4f} | {float(row['val_roc_auc']):.4f} |"
            for row in sampled_epochs
        ],
    ])

    return "\n".join([
        "## 3. Stratified Validation Split & Mini-Batch Training Loop",
        "",
        "### Split, DataLoader & Five-Step Batch Loop",
        f"- **Stratified 80/20 split:** Held out **20%** of `train_imputed.csv` (`{int(res['n_val']):,}` validation rows vs. `{int(res['n_train_sub']):,}` training rows) with `stratify=y_train` and `random_state=42`, while keeping `test_imputed.csv` (`{int(res['n_test']):,}` rows) held out.",
        f"- **Training loop (`batch_size={int(res['batch_size'])}`, shuffled):** Uses `DataLoader(..., batch_size=256, shuffle=True)` over `{int(res['epochs'])}` epochs (`lr = {float(res['lr']):.0e}`), executing per batch: (1) `optimizer.zero_grad()`, (2) forward pass, (3) loss, (4) `loss.backward()`, and (5) `optimizer.step()`.",
        f"- **Gradient-disabled evaluation (`{res['device']}`):** Validation and test evaluations run under `model.eval()` and `with torch.no_grad():`.",
        "",
        "### Training & Validation Trajectory",
        "",
        epoch_table,
        "",
        f"- **Final validation metrics:** PR-AUC = **{float(res['final_val_pr_auc']):.4f}**, ROC-AUC = **{float(res['final_val_roc_auc']):.4f}**.",
        f"- **Final held-out test metrics:** PR-AUC = **{float(res['final_test_pr_auc']):.4f}**, ROC-AUC = **{float(res['final_test_roc_auc']):.4f}**.",
    ])


import copy

TASK20_START = "<!-- NEURAL_TASK20_START -->"
TASK20_END = "<!-- NEURAL_TASK20_END -->"
CANCEL_MLP_WEIGHTS_PATH = PROJECT_ROOT / "models" / "cancel_mlp.pt"


def _raw_logits_np(
    model: nn.Module,
    X_dense: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute raw 1D logits on a dense array with gradient tracking disabled."""
    model.eval()
    ds = TensorDataset(torch.from_numpy(np.asarray(X_dense, dtype=np.float32)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            out = model(xb).squeeze(-1)
            chunks.append(out.detach().cpu().numpy())
    return np.concatenate(chunks, axis=0) if chunks else np.empty(0, dtype=np.float32)


def run_task20(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_epochs: int = 60,
    patience: int = 8,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    weights_path: Path = CANCEL_MLP_WEIGHTS_PATH,
) -> dict[str, object]:
    """Train with LR scheduler & early stopping (patience=8, cap=60), save best weights, and verify reload."""
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    y_full_train = _encode_binary_target(train_df[TARGET_COL])
    y_test = _encode_binary_target(test_df[TARGET_COL])

    freq_counts = compute_restaurant_freq_counts(train_df)
    feat_tr = make_feature_transformer(freq_counts)
    train_feat = feat_tr.transform(train_df)
    test_feat = feat_tr.transform(test_df)

    prep = _build_stage2_leakfree_preprocessor(train_feat)
    X_full_train_dense = _to_dense_float32(prep.fit_transform(train_feat))
    X_test_dense = _to_dense_float32(prep.transform(test_feat))

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_full_train_dense,
        y_full_train,
        test_size=0.20,
        stratify=y_full_train,
        random_state=42,
    )

    train_ds = TensorDataset(
        torch.from_numpy(np.asarray(X_tr, dtype=np.float32)),
        torch.from_numpy(np.asarray(y_tr, dtype=np.float32)),
    )
    val_ds = TensorDataset(
        torch.from_numpy(np.asarray(X_val, dtype=np.float32)),
        torch.from_numpy(np.asarray(y_val, dtype=np.float32)),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    in_features = int(X_tr.shape[1])
    model = CancellationChallengerMLP(in_features=in_features, hidden1=64, hidden2=32).to(device)
    criterion, optimizer, pos_weight_val = build_weighted_bce_and_adam(
        model=model,
        y_train=y_tr,
        device=device,
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    best_val_pr_auc = -1.0
    best_epoch = 0
    best_state_dict = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    epoch_rows: list[dict[str, float | int]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            # 1. Zero the gradients
            optimizer.zero_grad()
            # 2. Forward pass
            logits = model(xb).squeeze(-1)
            # 3. Loss
            loss = criterion(logits, yb)
            # 4. Backward pass
            loss.backward()
            # 5. Optimiser step
            optimizer.step()

            batch_len = int(yb.shape[0])
            running_loss += float(loss.item()) * batch_len
            n_seen += batch_len

        train_loss = running_loss / max(n_seen, 1)
        _, val_probs = _predict_logits_and_probs(model, val_loader, device)
        val_pr_auc = float(average_precision_score(y_val, val_probs))
        current_lr = float(optimizer.param_groups[0]["lr"])

        epoch_rows.append({
            "epoch": int(epoch),
            "train_loss": train_loss,
            "val_pr_auc": val_pr_auc,
            "lr": current_lr,
        })

        scheduler.step(val_pr_auc)

        if val_pr_auc > best_val_pr_auc + 1e-6:
            best_val_pr_auc = val_pr_auc
            best_epoch = int(epoch)
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state_dict, weights_path)

    # Fresh model reload & validation logits match assertion (within 1e-6)
    reloaded_model = CancellationChallengerMLP(in_features=in_features, hidden1=64, hidden2=32).to(device)
    reloaded_state = torch.load(weights_path, map_location=device)
    reloaded_model.load_state_dict(reloaded_state)

    best_model = CancellationChallengerMLP(in_features=in_features, hidden1=64, hidden2=32).to(device)
    best_model.load_state_dict(best_state_dict)

    logits_best = _raw_logits_np(best_model, X_val, device, batch_size=batch_size)
    logits_reloaded = _raw_logits_np(reloaded_model, X_val, device, batch_size=batch_size)
    max_logit_diff = float(np.max(np.abs(logits_best - logits_reloaded)))
    assert max_logit_diff <= 1e-6, (
        f"Reloaded model validation logits mismatch: max_diff={max_logit_diff:.2e} > 1e-6"
    )

    test_probs_best = 1.0 / (1.0 + np.exp(-np.clip(_raw_logits_np(reloaded_model, X_test_dense, device, batch_size=batch_size), -50.0, 50.0)))
    best_test_pr_auc = float(average_precision_score(y_test, test_probs_best))
    best_test_roc_auc = float(roc_auc_score(y_test, test_probs_best))

    print(
        f"Stage 3 Task 20 complete | epochs_ran={len(epoch_rows)}/{max_epochs} | "
        f"best_epoch={best_epoch} (best Val PR-AUC={best_val_pr_auc:.4f}, patience={patience}) | "
        f"saved={weights_path.relative_to(PROJECT_ROOT)} | reload_max_logit_diff={max_logit_diff:.2e} (<=1e-6) | "
        f"Best Test PR-AUC={best_test_pr_auc:.4f}, ROC-AUC={best_test_roc_auc:.4f}"
    )

    return {
        "max_epochs": int(max_epochs),
        "epochs_ran": int(len(epoch_rows)),
        "patience": int(patience),
        "best_epoch": int(best_epoch),
        "best_val_pr_auc": best_val_pr_auc,
        "best_test_pr_auc": best_test_pr_auc,
        "best_test_roc_auc": best_test_roc_auc,
        "pos_weight": pos_weight_val,
        "weights_rel_path": str(weights_path.relative_to(PROJECT_ROOT)),
        "max_logit_diff": max_logit_diff,
        "epoch_rows": epoch_rows,
    }


def render_task20_md(res: dict[str, object]) -> str:
    rows: list[dict[str, float | int]] = res["epoch_rows"]  # type: ignore[assignment]

    per_epoch_table = "\n".join([
        "| Epoch | Train Loss | Val PR-AUC | Learning Rate (`optimizer.param_groups[0]['lr']`) |",
        "|---:|---:|---:|---:|",
        *[
            f"| {int(r['epoch'])} | {float(r['train_loss']):.4f} | "
            f"{float(r['val_pr_auc']):.4f} | {float(r['lr']):.6g} |"
            for r in rows
        ],
    ])

    return "\n".join([
        "## 4. LR Scheduler, Early Stopping & Best-Checkpoint Reload Verification",
        "",
        "### Scheduler, Early Stopping & Checkpoint Reload",
        f"- **Scheduler & early stopping:** Trained with `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` monitoring validation PR-AUC, early stopping with `patience = {int(res['patience'])}` and an epoch cap of `{int(res['max_epochs'])}` (`{int(res['epochs_ran'])}` epochs run; best validation PR-AUC = **{float(res['best_val_pr_auc']):.4f}** at epoch **{int(res['best_epoch'])}**).",
        f"- **Checkpoint save & reload check:** Saved best weights to `{res['weights_rel_path']}` via `torch.save(...)`, loaded them into a freshly constructed `CancellationChallengerMLP`, and verified validation logits match within `1e-6` (max absolute difference = `{float(res['max_logit_diff']):.2e}`).",
        f"- **Best-checkpoint test performance:** Test PR-AUC = **{float(res['best_test_pr_auc']):.4f}**, Test ROC-AUC = **{float(res['best_test_roc_auc']):.4f}**.",
        "",
        "### Per-Epoch Training Log",
        "",
        per_epoch_table,
    ])

import json
import joblib
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score

TASK21_START = "<!-- NEURAL_TASK21_START -->"
TASK21_END = "<!-- NEURAL_TASK21_END -->"

STAGE2_MODEL_PATH = PROJECT_ROOT / "models" / "cancel_pipeline.joblib"
STAGE2_THRESHOLD_PATH = PROJECT_ROOT / "models" / "cancel_threshold.json"

COST_FN_INR = 120.0
COST_FP_INR = 15.0


def _eval_threshold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    """Compute PR-AUC, recall, precision, confusion matrix, and INR cost per 1,000 orders."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    n_orders = max(int(len(y_true)), 1)
    total_cost_inr = (COST_FN_INR * fn) + (COST_FP_INR * fp)
    cost_per_1000_inr = float((total_cost_inr / n_orders) * 1000.0)

    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "cost_per_1000_inr": cost_per_1000_inr,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def _select_threshold_by_cost(y_val: np.ndarray, val_probs: np.ndarray) -> tuple[float, float]:
    """Sweep thresholds 0.05..0.95 (step 0.01) on validation predictions only."""
    thresholds = [round(float(t), 2) for t in np.arange(0.05, 0.951, 0.01)]
    best_thr = 0.50
    best_cost = float("inf")
    for thr in thresholds:
        stats = _eval_threshold_metrics(y_val, val_probs, threshold=thr)
        cost = float(stats["cost_per_1000_inr"])
        if cost < best_cost:
            best_cost = cost
            best_thr = thr
    return best_thr, best_cost


def _build_serving_recommendation(
    stage2_label: str,
    s2: dict[str, float | int],
    nn_stats: dict[str, float | int],
) -> str:
    """Produce <=150-word serving recommendation covering accuracy, interpretability, and operating cost."""
    s2_pr = float(s2["pr_auc"])
    nn_pr = float(nn_stats["pr_auc"])
    s2_cost = float(s2["cost_per_1000_inr"])
    nn_cost = float(nn_stats["cost_per_1000_inr"])

    if nn_cost < s2_cost and nn_pr > s2_pr:
        text = (
            f"Serve the PyTorch MLP challenger (`models/cancel_mlp.pt`) over Stage 2's `{stage2_label}`, "
            f"contingent on pairing it with post-hoc feature attributions. On accuracy, the neural network achieves "
            f"higher test PR-AUC ({nn_pr:.4f} vs. {s2_pr:.4f}), with recall {float(nn_stats['recall']):.4f} and "
            f"precision {float(nn_stats['precision']):.4f} at its validation-tuned threshold ({float(nn_stats['threshold']):.2f}). "
            f"On operating cost, it lowers expected dispatch/call expense to INR {nn_cost:.2f} per 1,000 orders "
            f"(saving INR {s2_cost - nn_cost:.2f} per 1,000 orders versus Stage 2's INR {s2_cost:.2f}). "
            f"Its main trade-off is lower native interpretability than Stage 2's linear/tree models, which should be "
            f"mitigated by logging input feature contributions alongside high-risk flags."
        )
    else:
        text = (
            f"Serve the Stage 2 winning model (`{stage2_label}` in `models/cancel_pipeline.joblib`) rather than the "
            f"PyTorch MLP challenger. On accuracy, Stage 2 delivers competitive or stronger test PR-AUC "
            f"({s2_pr:.4f} vs. {nn_pr:.4f}; recall {float(s2['recall']):.4f} vs. {float(nn_stats['recall']):.4f}, "
            f"precision {float(s2['precision']):.4f} vs. {float(nn_stats['precision']):.4f}). On operating cost, "
            f"Stage 2 achieves INR {s2_cost:.2f} per 1,000 orders at its OOF-tuned threshold ({float(s2['threshold']):.2f}), "
            f"beating or matching the MLP's INR {nn_cost:.2f} per 1,000 orders without extra GPU/tensor runtime overhead. "
            f"Finally, Stage 2 offers superior interpretability through transparent coefficients and SHAP/tree rules "
            f"for operations teams auditing why confirmation calls are triggered."
        )

    word_count = len(text.split())
    assert word_count <= 150, f"Recommendation exceeds 150 words: {word_count} words"
    return text


def run_task21(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    weights_path: Path = CANCEL_MLP_WEIGHTS_PATH,
    stage2_model_path: Path = STAGE2_MODEL_PATH,
    stage2_threshold_path: Path = STAGE2_THRESHOLD_PATH,
    batch_size: int = 256,
) -> dict[str, object]:
    """Compare best Stage 2 model vs. PyTorch MLP challenger on test_df using non-test threshold tuning."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    y_full_train = _encode_binary_target(train_df[TARGET_COL])
    y_test = _encode_binary_target(test_df[TARGET_COL])

    # Recreate identical Stage 2 leak-free preprocessing & stratified 80/20 split (seed 42)
    freq_counts = compute_restaurant_freq_counts(train_df)
    feat_tr = make_feature_transformer(freq_counts)
    train_feat = feat_tr.transform(train_df)
    test_feat = feat_tr.transform(test_df)

    prep = _build_stage2_leakfree_preprocessor(train_feat)
    X_full_train_dense = _to_dense_float32(prep.fit_transform(train_feat))
    X_test_dense = _to_dense_float32(prep.transform(test_feat))

    _, X_val, _, y_val = train_test_split(
        X_full_train_dense,
        y_full_train,
        test_size=0.20,
        stratify=y_full_train,
        random_state=42,
    )

    # Load saved best MLP checkpoint
    in_features = int(X_test_dense.shape[1])
    mlp_model = CancellationChallengerMLP(in_features=in_features, hidden1=64, hidden2=32).to(device)
    mlp_model.load_state_dict(torch.load(weights_path, map_location=device))

    # Choose MLP operating threshold strictly on validation predictions (never on test set)
    val_logits = _raw_logits_np(mlp_model, X_val, device, batch_size=batch_size)
    val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -50.0, 50.0)))
    mlp_val_threshold, mlp_val_cost = _select_threshold_by_cost(y_val, val_probs)

    # Evaluate MLP on held-out test set at validation-chosen threshold
    test_logits = _raw_logits_np(mlp_model, X_test_dense, device, batch_size=batch_size)
    mlp_test_probs = 1.0 / (1.0 + np.exp(-np.clip(test_logits, -50.0, 50.0)))
    mlp_test_stats = _eval_threshold_metrics(y_test, mlp_test_probs, threshold=mlp_val_threshold)

    # Load best Stage 2 pipeline & its OOF cost-selected threshold
    stage2_pipe = joblib.load(stage2_model_path)
    stage2_meta = json.loads(stage2_threshold_path.read_text(encoding="utf-8"))
    stage2_threshold = float(stage2_meta["threshold"])
    stage2_label = str(stage2_meta.get("chosen_approach", "Stage 2 Best Pipeline"))

    stage2_test_probs = stage2_pipe.predict_proba(test_df)[:, 1]
    stage2_test_stats = _eval_threshold_metrics(y_test, stage2_test_probs, threshold=stage2_threshold)

    recommendation_text = _build_serving_recommendation(
        stage2_label=stage2_label,
        s2=stage2_test_stats,
        nn_stats=mlp_test_stats,
    )
    rec_word_count = len(recommendation_text.split())

    print(
        f"Stage 3 Task 21 complete | "
        f"Stage 2 ({stage2_label} @ {stage2_threshold:.2f}): PR-AUC={float(stage2_test_stats['pr_auc']):.4f}, "
        f"R={float(stage2_test_stats['recall']):.4f}, P={float(stage2_test_stats['precision']):.4f}, "
        f"Cost={float(stage2_test_stats['cost_per_1000_inr']):.2f} INR/1k | "
        f"PyTorch MLP (@ val-tuned {mlp_val_threshold:.2f}): PR-AUC={float(mlp_test_stats['pr_auc']):.4f}, "
        f"R={float(mlp_test_stats['recall']):.4f}, P={float(mlp_test_stats['precision']):.4f}, "
        f"Cost={float(mlp_test_stats['cost_per_1000_inr']):.2f} INR/1k | "
        f"rec_words={rec_word_count}<=150"
    )

    return {
        "stage2_label": stage2_label,
        "stage2_stats": stage2_test_stats,
        "mlp_val_threshold": mlp_val_threshold,
        "mlp_val_cost": mlp_val_cost,
        "mlp_stats": mlp_test_stats,
        "recommendation": recommendation_text,
        "rec_word_count": rec_word_count,
    }


def render_task21_md(res: dict[str, object]) -> str:
    s2: dict[str, float | int] = res["stage2_stats"]  # type: ignore[assignment]
    nn_s: dict[str, float | int] = res["mlp_stats"]  # type: ignore[assignment]
    stage2_label = str(res["stage2_label"])

    comparison_table = "\n".join([
        "| Model | Threshold Selection Basis | Operating Threshold | Test PR-AUC | Test Recall | Test Precision | Test Cost (INR / 1,000 orders) | Confusion Matrix `[[TN, FP], [FN, TP]]` |",
        "|---|---|---:|---:|---:|---:|---:|---|",
        f"| Best Stage 2 (`{stage2_label}`) | Training 5-fold OOF cost sweep | `{float(s2['threshold']):.2f}` | {float(s2['pr_auc']):.4f} | {float(s2['recall']):.4f} | {float(s2['precision']):.4f} | {float(s2['cost_per_1000_inr']):.2f} | `[[{s2['tn']}, {s2['fp']}], [{s2['fn']}, {s2['tp']}]]` |",
        f"| PyTorch MLP Challenger (`models/cancel_mlp.pt`) | Stratified 20% validation cost sweep (`{float(res['mlp_val_cost']):.2f}` INR/1k val) | `{float(nn_s['threshold']):.2f}` | {float(nn_s['pr_auc']):.4f} | {float(nn_s['recall']):.4f} | {float(nn_s['precision']):.4f} | {float(nn_s['cost_per_1000_inr']):.2f} | `[[{nn_s['tn']}, {nn_s['fp']}], [{nn_s['fn']}, {nn_s['tp']}]]` |",
    ])

    return "\n".join([
        "## 5. Held-Out Test Comparison vs. Stage 2 & Serving Recommendation",
        "",
        "### Held-Out Test Set Metrics at Non-Test Cost-Tuned Thresholds",
        "- **Threshold rule compliance:** Stage 2 uses its training out-of-fold cost-minimizing threshold (`models/cancel_threshold.json`), while the PyTorch MLP selects its threshold strictly on the stratified 20% validation split (`0.05` to `0.95`, step `0.01`, `120 * FN + 15 * FP`) before a single evaluation on `test_imputed.csv`.",
        "",
        comparison_table,
        "",
        f"### Serving Recommendation ({int(res['rec_word_count'])} words)",
        str(res["recommendation"]),
    ])

def main() -> None:
    train_path = DATA_DIR / "train_imputed.csv"
    test_path = DATA_DIR / "test_imputed.csv"
    if not train_path.exists() or not test_path.exists():
        train_path = DATA_DIR / "train.csv"
        test_path = DATA_DIR / "test.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    task17_res = run_task17(train_df, test_df)
    update_neural_report_block(TASK17_START, TASK17_END, render_task17_md(task17_res))

    task18_res = run_task18(train_df)
    update_neural_report_block(TASK18_START, TASK18_END, render_task18_md(task18_res))

    task19_res = run_task19(train_df, test_df)
    update_neural_report_block(TASK19_START, TASK19_END, render_task19_md(task19_res))

    task20_res = run_task20(train_df, test_df)
    update_neural_report_block(TASK20_START, TASK20_END, render_task20_md(task20_res))

    task21_res = run_task21(train_df, test_df)
    update_neural_report_block(TASK21_START, TASK21_END, render_task21_md(task21_res))

if __name__ == "__main__":
    main()