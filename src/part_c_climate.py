"""[組員 3 / Part C 負責人] Part C: Jena Climate 氣溫時間序列預測與誤差分析（優化版）。

優化重點：
1. 殘差目標預測 (PREDICT_DELTA=True)：改為預測「24 小時後氣溫變化量 ΔT = y - T_last」，
   推論時再加回 T_last，避免 RNN/LSTM/GRU 在極端高溫（>30°C）或低溫飽和。
2. 加入權重衰減 (weight_decay=1e-3) 與 ReduceLROnPlateau 學習率排程抑制過擬合。
3. 嚴格遵守實驗規則：先用 train/val 選模與調參並在 held-out test 評估產出報告圖表；
   最終存檔至 models/ 供助教隱藏集評分的模型，再以選出之最佳架構與 best_epoch
   在完整 climate_train.npz 上重訓，以涵蓋最新時間區段之天氣型態。

執行方式：
    python -u -m src.part_c_climate
"""

from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    CLIMATE_BUNDLE_PATH,
    CLIMATE_RNN_MODEL_PATH,
    PART_C_OUT_DIR,
    SEED,
)
from src.data_loader import load_climate, split_climate_time_order
from src.utils import (
    Timer,
    count_parameters,
    ensure_dirs,
    get_device,
    regression_metrics,
    save_figure,
    save_json,
    set_seed,
)

# 超參數設定（精簡容量，讓收斂穩定落在 15~25 epochs，避免過早早停）
BATCH_SIZE = 64
MAX_EPOCHS = 50
PATIENCE = 10
LR = 5e-4
WEIGHT_DECAY = 1e-3
HIDDEN_SIZE = 40
NUM_LAYERS = 2
DROPOUT = 0.30
LOSS_DELTA_WEIGHT = 0.08  # 加權 MSE 係數（重視劇烈變天樣本，但不過度影響平穩樣本）

# 殘差預測與風向向量設定（climate_train.npz 第 1 欄為 'T (degC)'）
PREDICT_DELTA = True
TEMP_COL_IDX = 1
WIND_VECTOR_TRANSFORM = True
RETRAIN_FINAL_ON_FULL_DATA = True
ALLOW_ENSEMBLE_IF_BEST = True  # 若 RNN+LSTM+GRU 平均在 Val RMSE 勝出，則存為最終模型


def transform_wind_features(X: np.ndarray) -> np.ndarray:
    """標準化前將風速 (11) 與風向角度 (13) 轉為物理風向量 (Wx, Wy)，消除 0°/360° 斷點。"""
    if not WIND_VECTOR_TRANSFORM:
        return X
    wd_rad = np.deg2rad(X[:, :, 13:14])
    wv = X[:, :, 11:12]
    wx = wv * np.cos(wd_rad)
    wy = wv * np.sin(wd_rad)
    X_out = X.copy()
    X_out[:, :, 13:14] = wx
    return np.concatenate([X_out, wy], axis=-1)


class ClimateRNNModel(nn.Module):
    """精簡版序列模型：7 個核心物理量 (p, T, rh, VPdef, wv, Wx, Wy) + 10 維差分 (17 維) -> RNN/LSTM/GRU -> Attention。"""

    def __init__(
        self,
        rnn_type: str = "GRU",
        input_size: int = 15,
        hidden_size: int = 40,
        num_layers: int = 2,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        _ = input_size  # 保留介面相容性
        aug_input_size = 17

        rnn_type_upper = rnn_type.upper()
        eff_dropout = dropout if num_layers > 1 else 0.0
        if rnn_type_upper == "RNN":
            self.rnn = nn.RNN(
                aug_input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=eff_dropout
            )
        elif rnn_type_upper == "LSTM":
            self.rnn = nn.LSTM(
                aug_input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=eff_dropout
            )
        elif rnn_type_upper == "GRU":
            self.rnn = nn.GRU(
                aug_input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=eff_dropout
            )
        else:
            raise ValueError(f"Unsupported rnn_type: {rnn_type}")

        self.attn = nn.Linear(hidden_size, 1)
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size * 2, 1)

    def _extract_physics_features(self, x: torch.Tensor) -> torch.Tensor:
        """抽取 7 個核心正交物理量 (p, T, rh, VPdef, wv, Wx, Wy) 及其 1h/6h/24h/48h 差分斜率。"""
        # x shape: (B, T, 15) -> 0:p, 1:T, 4:rh, 7:VPdef, 11:wv, 13:Wx, 14:Wy
        p = x[:, :, 0:1]
        t = x[:, :, 1:2]
        rh = x[:, :, 4:5]
        vpdef = x[:, :, 7:8]
        wv = x[:, :, 11:12]
        wx = x[:, :, 13:14]
        wy = x[:, :, 14:15]
        core = torch.cat([p, t, rh, vpdef, wv, wx, wy], dim=-1)  # 7 維

        # 1h 變化率 (2 維)
        dp_1h = torch.zeros_like(p)
        dp_1h[:, 1:, :] = p[:, 1:, :] - p[:, :-1, :]
        dt_1h = torch.zeros_like(t)
        dt_1h[:, 1:, :] = t[:, 1:, :] - t[:, :-1, :]

        # 6h 趨勢斜率 (5 維)
        dp_6h = torch.zeros_like(p)
        dp_6h[:, 6:, :] = p[:, 6:, :] - p[:, :-6, :]
        dt_6h = torch.zeros_like(t)
        dt_6h[:, 6:, :] = t[:, 6:, :] - t[:, :-6, :]
        drh_6h = torch.zeros_like(rh)
        drh_6h[:, 6:, :] = rh[:, 6:, :] - rh[:, :-6, :]
        dvp_6h = torch.zeros_like(vpdef)
        dvp_6h[:, 6:, :] = vpdef[:, 6:, :] - vpdef[:, :-6, :]
        dwv_6h = torch.zeros_like(wv)
        dwv_6h[:, 6:, :] = wv[:, 6:, :] - wv[:, :-6, :]

        # 24h / 48h 跨日演變 (3 維)
        dp_24h = torch.zeros_like(p)
        dp_24h[:, 24:, :] = p[:, 24:, :] - p[:, :-24, :]
        dt_24h = torch.zeros_like(t)
        dt_24h[:, 24:, :] = t[:, 24:, :] - t[:, :-24, :]
        dt_48h = torch.zeros_like(t)
        dt_48h[:, 48:, :] = t[:, 48:, :] - t[:, :-48, :]

        return torch.cat(
            [core, dp_1h, dt_1h, dp_6h, dt_6h, drh_6h, dvp_6h, dwv_6h, dp_24h, dt_24h, dt_48h],
            dim=-1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_aug = self._extract_physics_features(x)                  # (B, T, 15)
        out, _ = self.rnn(x_aug)                                   # (B, T, H)

        attn_weights = torch.softmax(self.attn(out), dim=1)        # (B, T, 1)
        context = torch.sum(out * attn_weights, dim=1)             # (B, H)

        last_hidden = out[:, -1, :]
        combined = torch.cat([last_hidden, context], dim=-1)

        feat = self.drop(self.norm(combined))
        return self.head(feat).squeeze(-1)


def scale_sequences(
    X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Fit StandardScaler across (N_train * T, F) and transform all splits."""
    n_tr, seq_len, n_feat = X_train.shape
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train.reshape(-1, n_feat)).reshape(n_tr, seq_len, n_feat)
    X_va_s = scaler.transform(X_val.reshape(-1, n_feat)).reshape(len(X_val), seq_len, n_feat)
    X_te_s = scaler.transform(X_test.reshape(-1, n_feat)).reshape(len(X_test), seq_len, n_feat)
    return X_tr_s.astype(np.float32), X_va_s.astype(np.float32), X_te_s.astype(np.float32), scaler


def make_seq_loader(
    X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool
) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y.astype(np.float32)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_rnn_with_early_stopping(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, list[float]], dict[str, torch.Tensor], int, int, float]:
    """Train sequence model with MSE loss, ReduceLROnPlateau, and Early Stopping."""
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    history: dict[str, list[float]] = {"train_rmse": [], "val_rmse": []}
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] = {}
    best_epoch = 1
    no_improve = 0
    stopped_epoch = MAX_EPOCHS

    with Timer() as t_train:
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            tr_sq_err, tr_n = 0.0, 0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                preds = model(xb)
                sq_err = (preds - yb) ** 2
                weights = 1.0 + LOSS_DELTA_WEIGHT * torch.abs(yb)
                loss = torch.mean(weights * sq_err)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                tr_sq_err += sq_err.sum().item()
                tr_n += len(yb)

            model.eval()
            va_sq_err, va_n = 0.0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    preds = model(xb)
                    loss = criterion(preds, yb)
                    va_sq_err += loss.item() * len(yb)
                    va_n += len(yb)

            tr_rmse = float(np.sqrt(tr_sq_err / tr_n))
            va_loss = va_sq_err / va_n
            va_rmse = float(np.sqrt(va_loss))
            history["train_rmse"].append(tr_rmse)
            history["val_rmse"].append(va_rmse)
            scheduler.step(va_loss)

            if epoch == 1 or epoch % 5 == 0:
                print(
                    f"    Epoch {epoch:02d}/{MAX_EPOCHS:02d} | "
                    f"train_rmse={tr_rmse:.4f}, val_rmse={va_rmse:.4f}",
                    flush=True,
                )

            if va_loss < best_val_loss - 1e-5:
                best_val_loss = va_loss
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= PATIENCE:
                    stopped_epoch = epoch
                    print(
                        f"    Early stopping triggered at epoch {epoch} (best={best_epoch})",
                        flush=True,
                    )
                    break

    return history, best_state, best_epoch, stopped_epoch, t_train.elapsed


@torch.no_grad()
def predict_seq(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=BATCH_SIZE, shuffle=False)
    preds = []
    for (xb,) in loader:
        preds.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(preds, axis=0)


def retrain_full_rnn(
    X_full: np.ndarray,
    y_full: np.ndarray,
    kwargs: dict[str, Any],
    epochs: int,
    device: torch.device,
) -> tuple[StandardScaler, dict[str, torch.Tensor]]:
    """Retrain the chosen RNN architecture on full climate_train.npz for final submission."""
    X_full_w = transform_wind_features(X_full)
    n_all, seq_len, n_feat = X_full_w.shape
    full_scaler = StandardScaler()
    X_full_s = (
        full_scaler.fit_transform(X_full_w.reshape(-1, n_feat))
        .reshape(n_all, seq_len, n_feat)
        .astype(np.float32)
    )
    target = y_full - X_full[:, -1, TEMP_COL_IDX] if PREDICT_DELTA else y_full

    set_seed(SEED)
    model = ClimateRNNModel(**kwargs).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    loader = make_seq_loader(X_full_s, target, BATCH_SIZE, shuffle=True)

    for _ in range(max(1, epochs)):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            sq_err = (preds - yb) ** 2
            weights = 1.0 + LOSS_DELTA_WEIGHT * torch.abs(yb)
            loss = torch.mean(weights * sq_err)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

    final_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    return full_scaler, final_state


def main() -> None:
    set_seed(SEED)
    ensure_dirs()
    device = get_device()
    print(f"[Part C] 使用運算裝置: {device} | PREDICT_DELTA={PREDICT_DELTA}", flush=True)

    X, y = load_climate()
    X_train, y_train, X_val, y_val, X_test, y_test, split_info = split_climate_time_order(X, y)
    print(f"[Part C] 時間序切分資訊: {split_info}", flush=True)

    X_train_w = transform_wind_features(X_train)
    X_val_w = transform_wind_features(X_val)
    X_test_w = transform_wind_features(X_test)
    X_tr, X_va, X_te, scaler = scale_sequences(X_train_w, X_val_w, X_test_w)

    # 目標轉換：若 PREDICT_DELTA=True，訓練目標為 ΔT = y - T_last
    t_last_tr = X_train[:, -1, TEMP_COL_IDX]
    t_last_va = X_val[:, -1, TEMP_COL_IDX]
    t_last_te = X_test[:, -1, TEMP_COL_IDX]

    y_tr_target = (y_train - t_last_tr) if PREDICT_DELTA else y_train
    y_va_target = (y_val - t_last_va) if PREDICT_DELTA else y_val

    comparison_rows: list[dict[str, Any]] = []
    model_preds_val: dict[str, np.ndarray] = {}
    model_preds_test: dict[str, np.ndarray] = {}
    val_scores: dict[str, float] = {}

    # 1. Baseline Linear Regression
    lin = LinearRegression()
    with Timer() as t_lin:
        lin.fit(X_tr.reshape(len(X_tr), -1), y_tr_target)
    lin_val_raw = lin.predict(X_va.reshape(len(X_va), -1))
    lin_test_raw = lin.predict(X_te.reshape(len(X_te), -1))
    lin_val_pred = (t_last_va + lin_val_raw) if PREDICT_DELTA else lin_val_raw
    lin_test_pred = (t_last_te + lin_test_raw) if PREDICT_DELTA else lin_test_raw

    lin_val_m = regression_metrics(y_val, lin_val_pred)
    lin_test_m = regression_metrics(y_test, lin_test_pred)
    comparison_rows.append({
        "Model": "LinearRegression",
        "Val RMSE": lin_val_m["rmse"],
        "Test RMSE": lin_test_m["rmse"],
        "Test MAE": lin_test_m["mae"],
        "Parameters": int(lin.coef_.size + 1),
        "Train Time (s)": t_lin.elapsed,
        "Stop Epoch": "-",
    })
    model_preds_test["LinearRegression"] = lin_test_pred
    val_scores["LinearRegression"] = lin_val_m["rmse"]

    # 2. Simple RNN, LSTM, GRU
    train_loader = make_seq_loader(X_tr, y_tr_target, BATCH_SIZE, shuffle=True)
    val_loader = make_seq_loader(X_va, y_va_target, BATCH_SIZE, shuffle=False)

    rnn_histories: dict[str, dict[str, list[float]]] = {}
    rnn_checkpoints: dict[str, dict[str, Any]] = {}
    best_epochs: dict[str, int] = {}
    stop_epochs: dict[str, int] = {}

    for rnn_type in ["RNN", "LSTM", "GRU"]:
        print(f"[Part C] 訓練 {rnn_type} ...", flush=True)
        set_seed(SEED)
        kwargs = {
            "rnn_type": rnn_type,
            "input_size": X_tr.shape[2],
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
        }
        model = ClimateRNNModel(**kwargs).to(device)
        hist, best_state, best_ep, stop_ep, train_sec = train_rnn_with_early_stopping(
            model, train_loader, val_loader, device
        )
        model.load_state_dict(best_state)

        va_raw = predict_seq(model, X_va, device)
        te_raw = predict_seq(model, X_te, device)
        va_pred = (t_last_va + va_raw) if PREDICT_DELTA else va_raw
        te_pred = (t_last_te + te_raw) if PREDICT_DELTA else te_raw

        va_m = regression_metrics(y_val, va_pred)
        te_m = regression_metrics(y_test, te_pred)

        rnn_histories[rnn_type] = hist
        best_epochs[rnn_type] = best_ep
        stop_epochs[rnn_type] = stop_ep
        rnn_checkpoints[rnn_type] = {"state_dict": best_state, "model_kwargs": kwargs}
        model_preds_val[rnn_type] = va_pred
        model_preds_test[rnn_type] = te_pred
        val_scores[rnn_type] = va_m["rmse"]

        comparison_rows.append({
            "Model": rnn_type,
            "Val RMSE": va_m["rmse"],
            "Test RMSE": te_m["rmse"],
            "Test MAE": te_m["mae"],
            "Parameters": count_parameters(model),
            "Train Time (s)": train_sec,
            "Stop Epoch": stop_ep,
        })

    # 3. 評估 RNN + LSTM + GRU 平均集成 (Ensemble)
    ens_val_pred = np.mean([model_preds_val[k] for k in ["RNN", "LSTM", "GRU"]], axis=0)
    ens_test_pred = np.mean([model_preds_test[k] for k in ["RNN", "LSTM", "GRU"]], axis=0)
    ens_val_m = regression_metrics(y_val, ens_val_pred)
    ens_test_m = regression_metrics(y_test, ens_test_pred)
    ens_name = "Ensemble(RNN+LSTM+GRU)"
    model_preds_test[ens_name] = ens_test_pred
    if ALLOW_ENSEMBLE_IF_BEST:
        val_scores[ens_name] = ens_val_m["rmse"]
    comparison_rows.append({
        "Model": ens_name,
        "Val RMSE": ens_val_m["rmse"],
        "Test RMSE": ens_test_m["rmse"],
        "Test MAE": ens_test_m["mae"],
        "Parameters": sum(r["Parameters"] for r in comparison_rows if r["Model"] in {"RNN", "LSTM", "GRU"}),
        "Train Time (s)": sum(r["Train Time (s)"] for r in comparison_rows if r["Model"] in {"RNN", "LSTM", "GRU"}),
        "Stop Epoch": "-",
    })

    # 繪製三種 RNN 的訓練與驗證曲線
    fig_c, axes_c = plt.subplots(1, 3, figsize=(15, 4.2))
    for idx, rnn_type in enumerate(["RNN", "LSTM", "GRU"]):
        h = rnn_histories[rnn_type]
        ep = range(1, len(h["train_rmse"]) + 1)
        axes_c[idx].plot(ep, h["train_rmse"], label="Train RMSE")
        axes_c[idx].plot(ep, h["val_rmse"], label="Val RMSE")
        axes_c[idx].set_title(f"{rnn_type} Curves (Stop={stop_epochs[rnn_type]})")
        axes_c[idx].set_xlabel("Epoch")
        axes_c[idx].set_ylabel("RMSE (°C)")
        axes_c[idx].legend()
        axes_c[idx].grid(True, alpha=0.3)
    save_figure(fig_c, PART_C_OUT_DIR / "c_rnn_training_curves.png")

    # 模型比較總表
    df_comp = pd.DataFrame(comparison_rows).sort_values(by="Val RMSE", ascending=True)
    df_comp.to_csv(PART_C_OUT_DIR / "c_model_comparison.csv", index=False)
    print("\n[Part C] 氣溫預測模型比較表：", flush=True)
    print(df_comp.to_string(index=False), flush=True)

    # 依驗證集 RMSE 選擇最佳模型，並於完整訓練集重訓以涵蓋最新時段
    best_name = min(val_scores, key=lambda k: val_scores[k])
    if best_name == "LinearRegression":
        final_scaler = scaler
        final_lin = lin
        if RETRAIN_FINAL_ON_FULL_DATA:
            X_full_w = transform_wind_features(X)
            n_all, seq_len, n_feat = X_full_w.shape
            final_scaler = StandardScaler()
            X_full_s = final_scaler.fit_transform(X_full_w.reshape(-1, n_feat)).reshape(n_all, -1)
            y_full_t = (y - X[:, -1, TEMP_COL_IDX]) if PREDICT_DELTA else y
            final_lin = LinearRegression().fit(X_full_s, y_full_t)
        joblib.dump(
            {
                "scaler": final_scaler,
                "model_type": "sklearn",
                "model_name": best_name,
                "model": final_lin,
                "predict_delta": PREDICT_DELTA,
                "temp_col_idx": TEMP_COL_IDX,
                "wind_vector_transform": WIND_VECTOR_TRANSFORM,
            },
            CLIMATE_BUNDLE_PATH,
        )
    elif best_name == "Ensemble(RNN+LSTM+GRU)":
        final_scaler = scaler
        ensemble_ckpts = []
        if RETRAIN_FINAL_ON_FULL_DATA:
            X_full_w = transform_wind_features(X)
            n_all, seq_len, n_feat = X_full_w.shape
            final_scaler = StandardScaler()
            final_scaler.fit(X_full_w.reshape(-1, n_feat))
            for r_type in ["RNN", "LSTM", "GRU"]:
                ep_cnt = max(12, best_epochs[r_type])
                print(
                    f"[Part C] 重訓集成成員 {r_type} (epochs={ep_cnt}) 於完整 climate_train.npz...",
                    flush=True,
                )
                _, r_state = retrain_full_rnn(
                    X, y, rnn_checkpoints[r_type]["model_kwargs"], ep_cnt, device
                )
                ensemble_ckpts.append({
                    "state_dict": r_state,
                    "model_kwargs": rnn_checkpoints[r_type]["model_kwargs"],
                })
        else:
            for r_type in ["RNN", "LSTM", "GRU"]:
                ensemble_ckpts.append(rnn_checkpoints[r_type])
        joblib.dump(
            {
                "scaler": final_scaler,
                "model_type": "pytorch_ensemble",
                "model_name": best_name,
                "model": None,
                "predict_delta": PREDICT_DELTA,
                "temp_col_idx": TEMP_COL_IDX,
                "wind_vector_transform": WIND_VECTOR_TRANSFORM,
            },
            CLIMATE_BUNDLE_PATH,
        )
        torch.save({"models": ensemble_ckpts}, CLIMATE_RNN_MODEL_PATH)
    else:
        final_scaler = scaler
        final_ckpt = rnn_checkpoints[best_name]
        if RETRAIN_FINAL_ON_FULL_DATA:
            ep_cnt = max(12, best_epochs[best_name])
            print(
                f"[Part C] 以最佳架構 {best_name} (epochs={ep_cnt}) "
                "在完整 climate_train.npz 重訓最終模型...",
                flush=True,
            )
            final_scaler, final_state = retrain_full_rnn(
                X, y, final_ckpt["model_kwargs"], ep_cnt, device
            )
            final_ckpt = {"state_dict": final_state, "model_kwargs": final_ckpt["model_kwargs"]}
        joblib.dump(
            {
                "scaler": final_scaler,
                "model_type": "pytorch",
                "model_name": best_name,
                "model": None,
                "predict_delta": PREDICT_DELTA,
                "temp_col_idx": TEMP_COL_IDX,
                "wind_vector_transform": WIND_VECTOR_TRANSFORM,
            },
            CLIMATE_BUNDLE_PATH,
        )
        torch.save(final_ckpt, CLIMATE_RNN_MODEL_PATH)

    print(f"[Part C] 已儲存最佳氣溫模型 ({best_name}) 至 {CLIMATE_BUNDLE_PATH}", flush=True)

    # 誤差分析：使用切分訓練後在 held-out test set 之預測
    best_test_pred = model_preds_test[best_name]
    abs_errors = np.abs(y_test - best_test_pred)
    top20_idx = np.argsort(abs_errors)[::-1][:20]

    df_top20 = pd.DataFrame({
        "test_index": top20_idx,
        "global_index": top20_idx + split_info["test_range"][0],
        "true_temp_C": y_test[top20_idx],
        "pred_temp_C": best_test_pred[top20_idx],
        "abs_error_C": abs_errors[top20_idx],
        "last_hour_temp_raw": X_test[top20_idx, -1, TEMP_COL_IDX],
    })
    df_top20.to_csv(PART_C_OUT_DIR / "c_top20_errors.csv", index=False)

    fig_err, axes_e = plt.subplots(1, 2, figsize=(13, 4.8))
    axes_e[0].scatter(y_test, best_test_pred, s=10, alpha=0.5)
    lims = [min(y_test.min(), best_test_pred.min()), max(y_test.max(), best_test_pred.max())]
    axes_e[0].plot(lims, lims, "r--", label="Ideal y=x")
    axes_e[0].set_title(f"Predicted vs True Temperature ({best_name})")
    axes_e[0].set_xlabel("True Temperature (°C)")
    axes_e[0].set_ylabel("Predicted Temperature (°C)")
    axes_e[0].legend()
    axes_e[0].grid(True, alpha=0.3)

    axes_e[1].plot(y_test[:300], label="True", linewidth=1.2)
    axes_e[1].plot(best_test_pred[:300], label="Predicted", linewidth=1.2, alpha=0.85)
    axes_e[1].set_title("Time-Series Forecast (First 300 Test Samples)")
    axes_e[1].set_xlabel("Test Sample Index (Chronological)")
    axes_e[1].set_ylabel("Temperature (°C)")
    axes_e[1].legend()
    axes_e[1].grid(True, alpha=0.3)
    save_figure(fig_err, PART_C_OUT_DIR / "c_pred_vs_true.png")

    save_json(
        {
            "split_info": split_info,
            "best_model_name": best_name,
            "predict_delta": PREDICT_DELTA,
            "retrained_on_full_data": RETRAIN_FINAL_ON_FULL_DATA,
            "best_epochs": best_epochs,
            "stop_epochs": stop_epochs,
        },
        PART_C_OUT_DIR / "c_climate_summary.json",
    )


if __name__ == "__main__":
    main()
