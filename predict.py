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

    def __init__(self):
        super().__init__()

        def conv_block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=3, padding=1
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),

                nn.Conv2d(
                    out_channels, out_channels,
                    kernel_size=3, padding=1
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),

                nn.MaxPool2d(kernel_size=2)
            )

        self.features = nn.Sequential(
            conv_block(3, 64),
            conv_block(64, 128),
            conv_block(128, 256)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

class ClimateRNNModel(nn.Module):
    """Sequence model matching src/part_c_climate.py (7 core features + diffs + RNN + Attention)."""

    def __init__(
        self,
        rnn_type: str = "GRU",
        input_size: int = 15,
        hidden_size: int = 40,
        num_layers: int = 2,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        _ = input_size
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
        p = x[:, :, 0:1]
        t = x[:, :, 1:2]
        rh = x[:, :, 4:5]
        vpdef = x[:, :, 7:8]
        wv = x[:, :, 11:12]
        wx = x[:, :, 13:14]
        wy = x[:, :, 14:15]
        core = torch.cat([p, t, rh, vpdef, wv, wx, wy], dim=-1)

        dp_1h = torch.zeros_like(p)
        dp_1h[:, 1:, :] = p[:, 1:, :] - p[:, :-1, :]
        dt_1h = torch.zeros_like(t)
        dt_1h[:, 1:, :] = t[:, 1:, :] - t[:, :-1, :]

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
        x_aug = self._extract_physics_features(x)
        out, _ = self.rnn(x_aug)
        attn_weights = torch.softmax(self.attn(out), dim=1)
        context = torch.sum(out * attn_weights, dim=1)
        last_hidden = out[:, -1, :]
        combined = torch.cat([last_hidden, context], dim=-1)
        feat = self.drop(self.norm(combined))
        return self.head(feat).squeeze(-1)


# ---------------------------------------------------------------------------
# 推論函式
# ---------------------------------------------------------------------------
def _write_csv(out_path: Path, ids: np.ndarray, preds: np.ndarray, is_int: bool) -> None:
    pred_col = preds.astype(int) if is_int else preds.astype(float)
    df = pd.DataFrame({"id": ids, "pred": pred_col})
    df.to_csv(out_path, index=False)


def predict_cifar_classical(
    models_dir: Path,
    data_dir: Path,
    out_dir: Path
) -> None:

    # Load trained SVM pipeline
    model = joblib.load(
        models_dir / "cifar_classical.joblib"
    )

    # Load hidden dataset
    with np.load(data_dir / "cifar_hidden_X.npz") as npz:
        ids = npz["id"]
        X = npz["X"]

    # Flatten and normalize pixels
    X_flat = (
        X.reshape(len(X), -1)
        .astype(np.float32) / 255.0
    )

    # Predict using the saved pipeline
    preds = model.predict(X_flat)

    # Save prediction CSV
    _write_csv(
        out_dir / "pred_cifar_classical.csv",
        ids,
        preds,
        is_int=True
    )


@torch.inference_mode()
def predict_cifar_cnn(
    models_dir: Path,
    data_dir: Path,
    out_dir: Path,
    device: torch.device
) -> None:

    # Load checkpoint
    checkpoint = torch.load(
        models_dir / "cifar_cnn.pth",
        map_location=device
    )

    # Restore model architecture and weights
    model = CIFARCNN().to(device)

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    model.eval()

    # Load hidden dataset
    with np.load(data_dir / "cifar_hidden_X.npz") as npz:
        ids = npz["id"]
        X = npz["X"]

    # Load training normalization statistics
    mean = np.asarray(
        checkpoint["mean"],
        dtype=np.float32
    )

    std = np.asarray(
        checkpoint["std"],
        dtype=np.float32
    )

    # Pixel normalization
    X = X.astype(np.float32) / 255.0

    # Channel-wise standardization
    X = (X - mean) / std

    # NHWC -> NCHW
    X = np.transpose(
        X, (0, 3, 1, 2)
    )

    X = np.ascontiguousarray(X)

    # Batch prediction
    preds_list = []
    batch_size = 128

    for i in range(0, len(X), batch_size):

        xb = torch.from_numpy(
            X[i:i + batch_size]
        ).to(device)

        logits = model(xb)

        preds = logits.argmax(dim=1)

        preds_list.append(
            preds.cpu().numpy()
        )

    preds = np.concatenate(preds_list)

    # Save prediction CSV
    _write_csv(
        out_dir / "pred_cifar_cnn.csv",
        ids,
        preds,
        is_int=True
    )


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

    X_in = X
    if bundle.get("wind_vector_transform", False):
        wd_rad = np.deg2rad(X[:, :, 13:14])
        wv = X[:, :, 11:12]
        wx = wv * np.cos(wd_rad)
        wy = wv * np.sin(wd_rad)
        X_out = X.copy()
        X_out[:, :, 13:14] = wx
        X_in = np.concatenate([X_out, wy], axis=-1)

    n, seq_len, n_feat = X_in.shape
    X_scaled = (
        bundle["scaler"]
        .transform(X_in.reshape(-1, n_feat))
        .reshape(n, seq_len, n_feat)
        .astype(np.float32)
    )

    if bundle["model_type"] == "sklearn":
        preds = bundle["model"].predict(X_scaled.reshape(n, -1))
    elif bundle["model_type"] == "pytorch_ensemble":
        ckpt_bundle = torch.load(
            models_dir / "climate_rnn.pt", map_location=device, weights_only=False
        )
        all_model_preds = []
        for sub_ckpt in ckpt_bundle["models"]:
            model = ClimateRNNModel(**sub_ckpt["model_kwargs"]).to(device)
            model.load_state_dict(sub_ckpt["state_dict"])
            model.eval()
            preds_list = []
            batch_size = 256
            for i in range(0, n, batch_size):
                xb = torch.from_numpy(X_scaled[i : i + batch_size]).to(device)
                preds_list.append(model(xb).cpu().numpy())
            all_model_preds.append(np.concatenate(preds_list, axis=0))
        preds = np.mean(all_model_preds, axis=0)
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

    if bundle.get("predict_delta", False):
        temp_idx = int(bundle.get("temp_col_idx", 1))
        preds = preds + X[:, -1, temp_idx].astype(np.float32)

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
