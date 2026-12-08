"""[組員 1 / Part A 負責人] Part A2: CIFAR-10 深度學習模型 (MLP 消融比較 + CNN)。

任務內容（對應 Spec Part A2）：
1. MLP (>= 2 隱藏層 + Softmax 輸出層)：
   以「ReLU + Adam」為 baseline，分別單獨改變一個條件進行兩組比較：
   - 比較一：ReLU vs. Sigmoid（皆用 Adam）
   - 比較二：Adam vs. SGD（皆用 ReLU）
   繪製三組實驗的 train / val 曲線。
2. CNN (Conv + ReLU + Pooling + FC + Softmax，>= 2 層捲積層)：
   訓練 CNN 並繪製 train / val loss 與 accuracy 曲線。
3. 儲存最佳 CNN 權重與標準化統計量至 models/cifar_cnn.pt（供 predict.py 載入），
   並將測試集預測機率與指標存至 outputs/part_a/ 供 Part A3 (part_a_eval.py) 使用。

執行方式：
    python -m src.part_a_nn
"""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import CIFAR_CNN_MODEL_PATH, PART_A_OUT_DIR, SEED
from src.data_loader import load_cifar, split_cifar
from src.utils import (
    Timer,
    classification_metrics,
    count_parameters,
    ensure_dirs,
    get_device,
    save_figure,
    save_json,
    set_seed,
)

# TODO (組員 A): 調整超參數（Epochs, Batch Size, Learning Rate, CNN 通道數等）以達到 Spec Tier 3 (acc >= 0.83)
# 若修改了 CIFARCNN 的網路層結構（不只是 channels/fc_dim/dropout），請同步通知「組員 D」更新 predict.py。
BATCH_SIZE = 128
MLP_EPOCHS = 20
MLP_LR_ADAM = 1e-3
MLP_LR_SGD = 1e-2

CNN_EPOCHS = 30
CNN_LR = 1e-3
CNN_CHANNELS = (32, 64, 128)
CNN_FC_DIM = 256


class CIFARMLP(nn.Module):
    """Fully-connected MLP for CIFAR-10 (>= 2 hidden layers, outputs raw logits)."""

    def __init__(
        self,
        input_dim: int = 32 * 32 * 3,
        hidden_dims: tuple[int, ...] = (512, 256),
        num_classes: int = 10,
        activation: str = "relu",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        act_cls = nn.ReLU if activation.lower() == "relu" else nn.Sigmoid
        layers: list[nn.Module] = [nn.Flatten()]
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(act_cls())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CIFARCNN(nn.Module):
    """Convolutional Neural Network for CIFAR-10 (>= 2 Conv layers, outputs raw logits)."""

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


def compute_channel_stats(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and std on training images (normalized to [0, 1])."""
    x_float = X_train.astype(np.float32) / 255.0
    mean = x_float.mean(axis=(0, 1, 2))
    std = x_float.std(axis=(0, 1, 2)) + 1e-7
    return mean, std


def make_image_loader(
    X: np.ndarray,
    y: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Normalize images with train-set stats and convert NHWC -> NCHW DataLoader."""
    x_norm = (X.astype(np.float32) / 255.0 - mean) / std
    x_nchw = np.transpose(x_norm, (0, 3, 1, 2))
    ds = TensorDataset(torch.from_numpy(x_nchw), torch.from_numpy(y.astype(np.int64)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_torch_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    device: torch.device,
    scheduler: Any = None,
) -> tuple[dict[str, list[float]], dict[str, torch.Tensor]]:
    """Train a PyTorch classifier and track best validation weights."""
    criterion = nn.CrossEntropyLoss()
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(yb)
            tr_correct += int((logits.argmax(dim=1) == yb).sum().item())
            tr_total += len(yb)

        if scheduler is not None:
            scheduler.step()

        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss += loss.item() * len(yb)
                va_correct += int((logits.argmax(dim=1) == yb).sum().item())
                va_total += len(yb)

        tr_loss_avg = tr_loss / tr_total
        va_loss_avg = va_loss / va_total
        tr_acc = tr_correct / tr_total
        va_acc = va_correct / va_total

        history["train_loss"].append(tr_loss_avg)
        history["val_loss"].append(va_loss_avg)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss={tr_loss_avg:.4f}, val_loss={va_loss_avg:.4f}, "
                f"train_acc={tr_acc:.4f}, val_acc={va_acc:.4f}"
            )

    return history, best_state


@torch.no_grad()
def predict_probs(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> np.ndarray:
    """Return predicted Softmax probabilities on a DataLoader."""
    model.eval()
    probs_list = []
    for xb, _ in loader:
        xb = xb.to(device)
        probs = torch.softmax(model(xb), dim=1)
        probs_list.append(probs.cpu().numpy())
    return np.concatenate(probs_list, axis=0)


def main() -> None:
    set_seed(SEED)
    ensure_dirs()
    device = get_device()
    print(f"[Part A2] 使用運算裝置: {device}")

    X, y = load_cifar()
    X_train, y_train, X_val, y_val, X_test, y_test = split_cifar(X, y)
    mean, std = compute_channel_stats(X_train)

    train_loader = make_image_loader(X_train, y_train, mean, std, BATCH_SIZE, shuffle=True)
    val_loader = make_image_loader(X_val, y_val, mean, std, BATCH_SIZE, shuffle=False)
    test_loader = make_image_loader(X_test, y_test, mean, std, BATCH_SIZE, shuffle=False)

    # 1. MLP 實驗 (ReLU+Adam vs Sigmoid+Adam vs ReLU+SGD)
    mlp_configs = [
        ("MLP_ReLU_Adam", "relu", "adam", MLP_LR_ADAM),
        ("MLP_Sigmoid_Adam", "sigmoid", "adam", MLP_LR_ADAM),
        ("MLP_ReLU_SGD", "relu", "sgd", MLP_LR_SGD),
    ]
    mlp_histories: dict[str, dict[str, list[float]]] = {}
    mlp_summary: dict[str, Any] = {}
    best_mlp_probs = None

    for name, act, opt_name, lr in mlp_configs:
        print(f"[Part A2] 訓練 {name} ...")
        set_seed(SEED)
        mlp = CIFARMLP(activation=act).to(device)
        opt = (
            torch.optim.Adam(mlp.parameters(), lr=lr)
            if opt_name == "adam"
            else torch.optim.SGD(mlp.parameters(), lr=lr, momentum=0.9)
        )
        with Timer() as t_train:
            hist, best_state = train_torch_classifier(
                mlp, train_loader, val_loader, opt, MLP_EPOCHS, device
            )
        mlp.load_state_dict(best_state)

        with Timer() as t_infer:
            test_probs = predict_probs(mlp, test_loader, device)
        test_pred = test_probs.argmax(axis=1)
        metrics = classification_metrics(y_test, test_pred)

        mlp_histories[name] = hist
        mlp_summary[name] = {
            "activation": act,
            "optimizer": opt_name,
            "lr": lr,
            "epochs": MLP_EPOCHS,
            "num_params": count_parameters(mlp),
            "best_val_acc": max(hist["val_acc"]),
            "test_accuracy": metrics["accuracy"],
            "test_macro_f1": metrics["macro_f1"],
            "train_time_sec": t_train.elapsed,
            "infer_time_sec": t_infer.elapsed,
        }
        if name == "MLP_ReLU_Adam":
            best_mlp_probs = test_probs

    # 繪製 MLP 兩組比較曲線
    fig_mlp, axes = plt.subplots(1, 2, figsize=(13, 5))
    epochs_x = range(1, MLP_EPOCHS + 1)
    for key, label in [("MLP_ReLU_Adam", "ReLU + Adam"), ("MLP_Sigmoid_Adam", "Sigmoid + Adam")]:
        axes[0].plot(epochs_x, mlp_histories[key]["train_acc"], "--", label=f"{label} (Train)")
        axes[0].plot(epochs_x, mlp_histories[key]["val_acc"], "-", label=f"{label} (Val)")
    axes[0].set_title("MLP Comparison 1: ReLU vs Sigmoid (Adam)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for key, label in [("MLP_ReLU_Adam", "ReLU + Adam"), ("MLP_ReLU_SGD", "ReLU + SGD")]:
        axes[1].plot(epochs_x, mlp_histories[key]["train_acc"], "--", label=f"{label} (Train)")
        axes[1].plot(epochs_x, mlp_histories[key]["val_acc"], "-", label=f"{label} (Val)")
    axes[1].set_title("MLP Comparison 2: Adam vs SGD (ReLU)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    save_figure(fig_mlp, PART_A_OUT_DIR / "a2_mlp_comparisons.png")

    # 2. CNN 實驗
    print("[Part A2] 訓練 CNN ...")
    set_seed(SEED)
    cnn_kwargs = {"channels": CNN_CHANNELS, "fc_dim": CNN_FC_DIM}
    cnn = CIFARCNN(**cnn_kwargs).to(device)
    cnn_opt = torch.optim.Adam(cnn.parameters(), lr=CNN_LR, weight_decay=1e-4)
    cnn_sched = torch.optim.lr_scheduler.CosineAnnealingLR(cnn_opt, T_max=CNN_EPOCHS)

    with Timer() as t_cnn_train:
        cnn_hist, cnn_best_state = train_torch_classifier(
            cnn, train_loader, val_loader, cnn_opt, CNN_EPOCHS, device, scheduler=cnn_sched
        )
    cnn.load_state_dict(cnn_best_state)

    with Timer() as t_cnn_infer:
        cnn_test_probs = predict_probs(cnn, test_loader, device)
    cnn_test_pred = cnn_test_probs.argmax(axis=1)
    cnn_metrics = classification_metrics(y_test, cnn_test_pred)
    print(
        f"[Part A2] CNN Test Accuracy={cnn_metrics['accuracy']:.4f}, "
        f"Macro-F1={cnn_metrics['macro_f1']:.4f}"
    )

    # 繪製 CNN Loss / Accuracy 曲線
    fig_cnn, axes_c = plt.subplots(1, 2, figsize=(12, 4.5))
    c_epochs = range(1, CNN_EPOCHS + 1)
    axes_c[0].plot(c_epochs, cnn_hist["train_loss"], label="Train Loss")
    axes_c[0].plot(c_epochs, cnn_hist["val_loss"], label="Val Loss")
    axes_c[0].set_title("CNN Training and Validation Loss")
    axes_c[0].set_xlabel("Epoch")
    axes_c[0].set_ylabel("Cross-Entropy Loss")
    axes_c[0].legend()
    axes_c[0].grid(True, alpha=0.3)

    axes_c[1].plot(c_epochs, cnn_hist["train_acc"], label="Train Acc")
    axes_c[1].plot(c_epochs, cnn_hist["val_acc"], label="Val Acc")
    axes_c[1].set_title("CNN Training and Validation Accuracy")
    axes_c[1].set_xlabel("Epoch")
    axes_c[1].set_ylabel("Accuracy")
    axes_c[1].legend()
    axes_c[1].grid(True, alpha=0.3)
    save_figure(fig_cnn, PART_A_OUT_DIR / "a2_cnn_curves.png")

    # 儲存 CNN 模型與前處理統計量至 models/cifar_cnn.pt（供 predict.py 載入）
    torch.save(
        {
            "state_dict": cnn_best_state,
            "model_kwargs": cnn_kwargs,
            "mean": mean,
            "std": std,
        },
        CIFAR_CNN_MODEL_PATH,
    )
    print(f"[Part A2] 已儲存 CNN 模型至 {CIFAR_CNN_MODEL_PATH}")

    # 儲存測試集預測與機率供 Part A3 (part_a_eval.py) 使用
    np.savez(
        PART_A_OUT_DIR / "nn_test_outputs.npz",
        y_test=y_test,
        mlp_probs=best_mlp_probs,
        cnn_probs=cnn_test_probs,
        cnn_pred=cnn_test_pred,
    )
    save_json(
        {
            "mlp": mlp_summary,
            "cnn": {
                "model_kwargs": cnn_kwargs,
                "optimizer": "Adam",
                "lr": CNN_LR,
                "epochs": CNN_EPOCHS,
                "num_params": count_parameters(cnn),
                "best_val_acc": max(cnn_hist["val_acc"]),
                "test_accuracy": cnn_metrics["accuracy"],
                "test_macro_f1": cnn_metrics["macro_f1"],
                "train_time_sec": t_cnn_train.elapsed,
                "infer_time_sec": t_cnn_infer.elapsed,
            },
        },
        PART_A_OUT_DIR / "a2_nn_results.json",
    )


if __name__ == "__main__":
    main()
