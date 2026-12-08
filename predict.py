"""TA 批改用統一推論腳本（完全獨立，不依賴 src/，僅需 predict.py + models/ + requirements.txt）。

使用方式：
    python predict.py --data-dir <folder> --out-dir <output folder>
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 自包含的模型架構定義（與 src/nn_architectures.py 保持完全一致，確保獨立資料夾可執行）
# ---------------------------------------------------------------------------
class CIFARCNN(nn.Module):
    """Convolutional Neural Network for CIFAR-10."""

    def __init__(
        self,
        num_classes: int = 10,
        channels: tuple[int, int, int] = (32, 64, 128),
        fc_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        c1, c2, c3 = channels
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 4 * 4, fc_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class ClimateRNNModel(nn.Module):
    """Sequence model supporting Simple RNN, LSTM, and GRU."""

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


# ---------------------------------------------------------------------------
# 推論函式
# ---------------------------------------------------------------------------
def _write_csv(out_path: Path, ids: np.ndarray, preds: np.ndarray, is_int: bool) -> None:
    pred_col = preds.astype(int) if is_int else preds.astype(float)
    df = pd.DataFrame({"id": ids, "pred": pred_col})
    df.to_csv(out_path, index=False)


def predict_cifar_classical(models_dir: Path, data_dir: Path, out_dir: Path) -> None:
    bundle = joblib.load(models_dir / "cifar_classical.joblib")
    npz = np.load(data_dir / "cifar_hidden_X.npz")
    ids, X = npz["id"], npz["X"]

    X_flat = X.reshape(len(X), -1).astype(np.float32) / 255.0
    X_proc = bundle["scaler"].transform(X_flat)
    if bundle.get("pca") is not None:
        X_proc = bundle["pca"].transform(X_proc)

    preds = bundle["model"].predict(X_proc)
    _write_csv(out_dir / "pred_cifar_classical.csv", ids, preds, is_int=True)


@torch.no_grad()
def predict_cifar_cnn(
    models_dir: Path, data_dir: Path, out_dir: Path, device: torch.device
) -> None:
    ckpt = torch.load(models_dir / "cifar_cnn.pt", map_location=device, weights_only=False)
    model = CIFARCNN(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    npz = np.load(data_dir / "cifar_hidden_X.npz")
    ids, X = npz["id"], npz["X"]

    mean = np.asarray(ckpt["mean"], dtype=np.float32)
    std = np.asarray(ckpt["std"], dtype=np.float32)
    x_norm = (X.astype(np.float32) / 255.0 - mean) / std
    x_nchw = np.transpose(x_norm, (0, 3, 1, 2))

    preds_list = []
    batch_size = 256
    for i in range(0, len(x_nchw), batch_size):
        xb = torch.from_numpy(x_nchw[i : i + batch_size]).to(device)
        logits = model(xb)
        preds_list.append(logits.argmax(dim=1).cpu().numpy())

    preds = np.concatenate(preds_list, axis=0)
    _write_csv(out_dir / "pred_cifar_cnn.csv", ids, preds, is_int=True)


def predict_housing(models_dir: Path, data_dir: Path, out_dir: Path) -> None:
    bundle = joblib.load(models_dir / "housing_model.joblib")
    npz = np.load(data_dir / "housing_hidden_X.npz")
    ids, X = npz["id"], npz["X"]

    X_in = bundle["preprocessor"].transform(X) if bundle.get("preprocessor") is not None else X
    preds = bundle["model"].predict(X_in)
    _write_csv(out_dir / "pred_housing.csv", ids, preds, is_int=False)


@torch.no_grad()
def predict_climate(
    models_dir: Path, data_dir: Path, out_dir: Path, device: torch.device
) -> None:
    bundle = joblib.load(models_dir / "climate_bundle.joblib")
    npz = np.load(data_dir / "climate_hidden_X.npz")
    ids, X = npz["id"], npz["X"]

    n, seq_len, n_feat = X.shape
    X_scaled = (
        bundle["scaler"]
        .transform(X.reshape(-1, n_feat))
        .reshape(n, seq_len, n_feat)
        .astype(np.float32)
    )

    if bundle["model_type"] == "sklearn":
        preds = bundle["model"].predict(X_scaled.reshape(n, -1))
    else:
        ckpt = torch.load(
            models_dir / "climate_rnn.pt", map_location=device, weights_only=False
        )
        model = ClimateRNNModel(**ckpt["model_kwargs"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        preds_list = []
        batch_size = 256
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(X_scaled[i : i + batch_size]).to(device)
            preds_list.append(model(xb).cpu().numpy())
        preds = np.concatenate(preds_list, axis=0)

    _write_csv(out_dir / "pred_climate.csv", ids, preds, is_int=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference on hidden test sets.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder containing *_hidden_X.npz")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output folder for prediction CSVs")
    args = parser.parse_args()

    models_dir = Path(__file__).resolve().parent / "models"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    predict_cifar_classical(models_dir, args.data_dir, args.out_dir)
    predict_cifar_cnn(models_dir, args.data_dir, args.out_dir, device)
    predict_housing(models_dir, args.data_dir, args.out_dir)
    predict_climate(models_dir, args.data_dir, args.out_dir, device)
    print(f"[predict.py] 成功輸出 4 份預測 CSV 至: {args.out_dir}")


if __name__ == "__main__":
    main()
