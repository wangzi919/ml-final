"""[組員 3 / Part C 負責人] Part C: Jena Climate 氣溫時間序列預測與誤差分析。

任務內容（對應 Spec Part C）：
1. 嚴格依時間順序切分 train / val / held-out test（不可隨機切分，避免相鄰視窗資料洩漏）。
2. 僅用訓練集統計量對 14 個氣象特徵進行標準化。
3. Baseline Linear Regression：將每個樣本展平為 1,008 維 (72*14) 直接訓練。
4. 訓練 Simple RNN、LSTM、GRU（輸入 72x14 序列，輸出 24 小時後氣溫），
   使用 Early Stopping 並繪製 train / val loss 曲線、記錄停止的 epoch。
5. 比較 4 個模型的 RMSE、MAE、參數量與訓練時間成一總表。
6. 挑選誤差最大的前 20 筆樣本與繪製 predicted vs true 圖進行誤差型態分析。
7. 儲存表現最佳的模型與標準化器至 models/climate_bundle.joblib (與 climate_rnn.pt)
   供 predict.py 載入。

執行方式：
    python -m src.part_c_climate
"""

from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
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

# TODO (組員 C): 調整序列模型超參數與 Early Stopping 耐心值，力拼 Spec Tier 3 (RMSE <= 3.0)
# 若修改了 ClimateRNNModel 的網路結構（不只是 hidden_size/num_layers/dropout/rnn_type），請通知「組員 D」同步更新 predict.py。
BATCH_SIZE = 64
MAX_EPOCHS = 50
PATIENCE = 7
LR = 1e-3
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2


class ClimateRNNModel(nn.Module):
    """Sequence model supporting Simple RNN, LSTM, and GRU for temperature forecasting."""

    def __init__(
        self,
        rnn_type: str = "LSTM",
        input_size: int = 14,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        rnn_type_upper = rnn_type.upper()
        eff_dropout = dropout if num_layers > 1 else 0.0
        if rnn_type_upper == "RNN":
            self.rnn = nn.RNN(
                input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=eff_dropout
            )
        elif rnn_type_upper == "LSTM":
            self.rnn = nn.LSTM(
                input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=eff_dropout
            )
        elif rnn_type_upper == "GRU":
            self.rnn = nn.GRU(
                input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=eff_dropout
            )
        else:
            raise ValueError(f"Unsupported rnn_type: {rnn_type}")
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)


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
) -> tuple[dict[str, list[float]], dict[str, torch.Tensor], int, float]:
    """Train sequence model with MSE loss and Early Stopping on validation loss."""
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    history: dict[str, list[float]] = {"train_rmse": [], "val_rmse": []}
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] = {}
    best_epoch = 0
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
                loss = criterion(preds, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                tr_sq_err += loss.item() * len(yb)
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
                    print(f"    Early stopping triggered at epoch {epoch} (best={best_epoch})")
                    break

    return history, best_state, stopped_epoch, t_train.elapsed


@torch.no_grad()
def predict_seq(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=BATCH_SIZE, shuffle=False)
    preds = []
    for (xb,) in loader:
        preds.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(preds, axis=0)


def main() -> None:
    set_seed(SEED)
    ensure_dirs()
    device = get_device()
    print(f"[Part C] 使用運算裝置: {device}")

    X, y = load_climate()
    X_train, y_train, X_val, y_val, X_test, y_test, split_info = split_climate_time_order(X, y)
    print(f"[Part C] 時間序切分資訊: {split_info}")

    X_tr, X_va, X_te, scaler = scale_sequences(X_train, X_val, X_test)

    comparison_rows: list[dict[str, Any]] = []
    model_preds_test: dict[str, np.ndarray] = {}
    val_scores: dict[str, float] = {}

    # 1. Baseline Linear Regression (使用小 alpha 的 Ridge 或 LinearRegression 避免共線性爆炸，預設 LinearRegression 規範)
    # TODO (組員 C): Spec 要求 Linear Regression baseline；此處使用 LinearRegression（若遇共線性可記錄並比較 Ridge）
    from sklearn.linear_model import LinearRegression

    lin = LinearRegression()
    with Timer() as t_lin:
        lin.fit(X_tr.reshape(len(X_tr), -1), y_train)
    lin_val_pred = lin.predict(X_va.reshape(len(X_va), -1))
    lin_test_pred = lin.predict(X_te.reshape(len(X_te), -1))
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
    _ = Ridge  # keep optional import

    # 2. Simple RNN, LSTM, GRU
    train_loader = make_seq_loader(X_tr, y_train, BATCH_SIZE, shuffle=True)
    val_loader = make_seq_loader(X_va, y_val, BATCH_SIZE, shuffle=False)

    rnn_histories: dict[str, dict[str, list[float]]] = {}
    rnn_checkpoints: dict[str, dict[str, Any]] = {}
    stop_epochs: dict[str, int] = {}

    for rnn_type in ["RNN", "LSTM", "GRU"]:
        print(f"[Part C] 訓練 {rnn_type} ...")
        set_seed(SEED)
        kwargs = {
            "rnn_type": rnn_type,
            "input_size": X_tr.shape[2],
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
        }
        model = ClimateRNNModel(**kwargs).to(device)
        hist, best_state, stop_ep, train_sec = train_rnn_with_early_stopping(
            model, train_loader, val_loader, device
        )
        model.load_state_dict(best_state)

        va_pred = predict_seq(model, X_va, device)
        te_pred = predict_seq(model, X_te, device)
        va_m = regression_metrics(y_val, va_pred)
        te_m = regression_metrics(y_test, te_pred)

        rnn_histories[rnn_type] = hist
        stop_epochs[rnn_type] = stop_ep
        rnn_checkpoints[rnn_type] = {"state_dict": best_state, "model_kwargs": kwargs}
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
    print("\n[Part C] 氣溫預測模型比較表：")
    print(df_comp.to_string(index=False))

    # 依驗證集 RMSE 選擇最佳模型並儲存至 models/
    best_name = min(val_scores, key=lambda k: val_scores[k])
    if best_name == "LinearRegression":
        joblib.dump(
            {
                "scaler": scaler,
                "model_type": "sklearn",
                "model_name": best_name,
                "model": lin,
            },
            CLIMATE_BUNDLE_PATH,
        )
    else:
        joblib.dump(
            {
                "scaler": scaler,
                "model_type": "pytorch",
                "model_name": best_name,
                "model": None,
            },
            CLIMATE_BUNDLE_PATH,
        )
        torch.save(rnn_checkpoints[best_name], CLIMATE_RNN_MODEL_PATH)

    print(f"[Part C] 已儲存最佳氣溫模型 ({best_name}) 至 {CLIMATE_BUNDLE_PATH}")

    # 誤差分析：Predicted vs True 與 Top 20 最大誤差樣本
    best_test_pred = model_preds_test[best_name]
    abs_errors = np.abs(y_test - best_test_pred)
    top20_idx = np.argsort(abs_errors)[::-1][:20]

    df_top20 = pd.DataFrame({
        "test_index": top20_idx,
        "global_index": top20_idx + split_info["test_range"][0],
        "true_temp_C": y_test[top20_idx],
        "pred_temp_C": best_test_pred[top20_idx],
        "abs_error_C": abs_errors[top20_idx],
        "last_hour_temp_raw": X_test[top20_idx, -1, 1] if X_test.shape[2] > 1 else np.nan,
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
            "stop_epochs": stop_epochs,
        },
        PART_C_OUT_DIR / "c_climate_summary.json",
    )


if __name__ == "__main__":
    main()
